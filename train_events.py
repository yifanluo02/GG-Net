"""Train and evaluate the reference model on user prepared event partitions."""
from dataclasses import asdict
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from model import Config, FloodSurrogate
from run import predict, add_model_arguments, model_config

GEOMETRY = ("mesh_xy", "manhole_to_mesh")
PARTITIONS = ("training", "validation", "evaluation")


def read_manifest(path):
    manifest = json.loads(path.read_text())
    seen_paths = set()
    seen_ids = set()
    partitions = {}
    for partition in PARTITIONS:
        entries = []
        for entry in manifest[partition]:
            source = (path.parent / entry["path"]).resolve(strict=True)
            event_id = entry["id"]
            if source in seen_paths or event_id in seen_ids:
                raise ValueError("An event appears in multiple manifest entries.")
            seen_paths.add(source)
            seen_ids.add(event_id)
            entries.append((event_id, source))
        if not entries:
            raise ValueError(f"The {partition} partition is empty.")
        partitions[partition] = entries
    return partitions


def read_event(path, geometry):
    with np.load(path, allow_pickle=False) as arrays:
        if not all(np.array_equal(arrays[k], geometry[k]) for k in GEOMETRY):
            raise ValueError("Events should share the declared mesh and node mapping.")
        return {k: torch.from_numpy(arrays[k].copy()).cuda() for k in arrays if k not in GEOMETRY}


def loss_and_scores(model, data):
    outputs = predict(model, data)
    loss = torch.zeros((), device="cuda")
    scores = {}
    for name, prediction in outputs.items():
        domain = name[-2:]
        truth = data[f"target_{domain}"]
        if truth.shape != prediction.shape:
            raise ValueError("Target and prediction shapes differ.")
        error = prediction - truth
        key = f"valid_{domain}"
        if key in data:
            mask = data[key]
            if mask.dtype != torch.bool or mask.shape != truth.shape:
                raise ValueError("Validity masks should be Boolean arrays matching the targets.")
            error = error[mask]
        if not error.numel() or not torch.isfinite(error).all():
            raise ValueError("Valid target positions should have finite errors.")
        mse = error.square().mean()
        loss = loss + mse
        scores[domain] = {"mae": float(error.detach().abs().mean()), "rmse": float(mse.detach().sqrt()),
                          "count": error.numel()}
    return loss, scores


def evaluate(model, entries, geometry):
    model.eval()
    rows = {}
    losses = []
    with torch.no_grad():
        for name, path in entries:
            loss, rows[name] = loss_and_scores(model, read_event(path, geometry))
            losses.append(float(loss))
    return sum(losses) / len(losses), rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path, nargs="?")
    parser.add_argument("output", type=Path)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--selection", choices=("best", "final"), default="best")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--train", type=Path, nargs="+")
    parser.add_argument("--validation", type=Path, nargs="+")
    parser.add_argument("--test", type=Path, nargs="+")
    add_model_arguments(parser)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required.")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    if args.epochs < 1 or args.patience < 0:
        raise ValueError("Provide positive epochs and nonnegative patience.")
    if args.selection == "final" and args.patience:
        raise ValueError("Fixed final epoch selection requires zero patience.")
    if args.manifest:
        if any((args.train, args.validation, args.test)):
            raise ValueError("Use a manifest or explicit event lists.")
        partitions = read_manifest(args.manifest)
    else:
        partitions = {}
        seen = set()
        for name, paths in zip(PARTITIONS, (args.train, args.validation, args.test)):
            if not paths:
                raise ValueError("Provide training, validation, and test event paths.")
            entries = []
            for path in paths:
                resolved = path.resolve(strict=True)
                if resolved in seen:
                    raise ValueError("An event appears in more than one partition.")
                seen.add(resolved)
                entries.append((str(resolved), resolved))
            partitions[name] = entries
    with np.load(partitions["training"][0][1], allow_pickle=False) as first:
        geometry = {key: first[key].copy() for key in GEOMETRY}
    config = model_config(args)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = FloodSurrogate(config).cuda()
    model.prepare_geometry(geometry["mesh_xy"], geometry["manhole_to_mesh"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0001)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "best.pt"
    best_loss = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        training_losses = []
        for i in rng.permutation(len(partitions["training"])):
            _, path = partitions["training"][i]
            optimizer.zero_grad()
            loss, _ = loss_and_scores(model, read_event(path, geometry))
            loss.backward()
            optimizer.step()
            training_losses.append(float(loss.detach()))
        val_loss, _ = evaluate(model, partitions["validation"], geometry)
        history.append({"epoch": epoch, "training": float(np.mean(training_losses)), "validation": val_loss})
        if val_loss < best_loss or args.selection == "final":
            best_loss, best_epoch = val_loss, epoch
            temp = checkpoint.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "config": asdict(config), "epoch": epoch}, temp)
            temp.replace(checkpoint)
        if args.patience and epoch - best_epoch >= args.patience:
            break
    best = torch.load(checkpoint, map_location="cuda", weights_only=True)
    model.load_state_dict(best["model"])
    _, scores = evaluate(model, partitions["evaluation"], geometry)
    report = {"learning_rate": args.learning_rate, "selection": args.selection, "selected_epoch": best_epoch, "history": history, "evaluation": scores,
              "units": "Prepared target units", "seed": args.seed, "config": asdict(config),
              "partitions": {k: [name for name, _ in v] for k, v in partitions.items()}}
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
