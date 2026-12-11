"""Run a schema example or train and evaluate on prepared event arrays."""
import argparse
import sys
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import torch
from model import Config, FloodSurrogate


def example(path):
    from scipy.spatial import Delaunay
    rng = np.random.default_rng(4)
    nodes, steps = 12, 12
    vertices = rng.uniform(0, 1000, (180, 2)).astype("float32")
    mesh = Delaunay(vertices)
    triangles = mesh.simplices.astype("int64")
    centers = vertices[triangles].mean(axis=1)
    cells = len(centers)
    from collections import deque
    boundary = np.flatnonzero((mesh.neighbors < 0).any(axis=1))
    layers = np.full(cells, -1, dtype=int)
    layers[boundary] = 0
    queue = deque(boundary.tolist())
    while queue:
        cell = queue.popleft()
        for neighbor in mesh.neighbors[cell]:
            if neighbor >= 0 and layers[neighbor] < 0:
                layers[neighbor] = layers[cell] + 1
                queue.append(int(neighbor))
    eligible = np.flatnonzero(layers >= 2)
    selected = [int(eligible[np.argmin(np.sum((centers[eligible] - [500, 500]) ** 2, axis=1))])]
    for _ in range(9):
        distances = ((centers[:, None, :] - centers[selected][None, :, :]) ** 2).sum(axis=2).min(axis=1)
        selected.append(int(eligible[np.argmax(distances[eligible])]))
    np.savez(path, mesh_xy=centers, vertices=vertices, triangles=triangles,
             manhole_to_mesh=np.array([selected[0], selected[0], *selected[1:], -1], dtype="int64"),
             node_initial=np.zeros((nodes, 1), "float32"),
             edge_index=np.array([np.arange(nodes), np.roll(np.arange(nodes), -1)]),
             rainfall=rng.uniform(0, 1, steps + 1).astype("float32"),
             edge_attributes=rng.uniform(0, 1, (nodes, 4)).astype("float32"),
             surface_initial=rng.uniform(0, 1, (cells, 5)).astype("float32"),
             target_1d=rng.uniform(0, 1, (steps, nodes)).astype("float32"),
             target_2d=rng.uniform(0, 1, (steps, cells)).astype("float32"))


    with np.load(path) as stored:
        arrays = {key: stored[key].copy() for key in stored.files}
    for key in ("node_initial", "manhole_to_mesh", "edge_attributes"):
        arrays[key] = np.delete(arrays[key], 1, axis=0)
    arrays["target_1d"] = np.delete(arrays["target_1d"], 1, axis=1)
    count = len(arrays["node_initial"])
    arrays["edge_index"] = np.array([np.arange(count), np.roll(np.arange(count), -1)])
    np.savez(path, **arrays)


def event(path, device):
    with np.load(path, allow_pickle=False) as data:
        return {k: torch.from_numpy(data[k].copy()).to(device) for k in data.files}


def predict(model, data):
    return model(data["node_initial"], data["edge_index"], data["edge_attributes"],
                 data["surface_initial"], data["rainfall"], len(data["rainfall"]) - 1)


def add_model_arguments(parser):
    parser.add_argument("--quick-demo", action="store_true")
    for name, kind in [("hidden", int), ("grid", int), ("modes", int),
                       ("steps", int), ("input-radius", float), ("output-neighbors", int)]:
        parser.add_argument("--" + name, type=kind)


def model_config(args):
    config = Config(**json.loads(args.config.read_text())) if args.config else Config()
    if args.quick_demo:
        config.hidden, config.grid, config.modes, config.input_radius = 32, 32, 8, 0.15
    for name in ("hidden", "grid", "modes", "steps", "input_radius", "output_neighbors"):
        value = getattr(args, name)
        if value is not None:
            setattr(config, name, value)
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", type=Path)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--make-example", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--surface-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--no-feedback", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    add_model_arguments(parser)
    args = parser.parse_args()
    demo = args.demo or len(sys.argv) == 1
    if demo:
        if args.event or args.checkpoint or args.config:
            parser.error("The demo uses the bundled event and starts a fresh model.")
        args.event = Path(__file__).resolve().parent / "examples/synthetic.npz"
        args.output = args.output or Path(__file__).resolve().parent / "results/demo"
        args.quick_demo = True
    if args.event is None or args.output is None:
        parser.error("Provide event and output paths, or use the demo option.")
    args.epochs = args.epochs if args.epochs is not None else (1000 if demo else 0)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.make_example:
        args.event.parent.mkdir(parents=True, exist_ok=True)
        example(args.event)
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required for training and inference.")
    torch.manual_seed(4)
    data = event(args.event, args.device)
    if args.epochs < 0:
        raise ValueError("Epoch count should be nonnegative.")
    if args.checkpoint and (args.config or args.quick_demo or any(
            getattr(args, name) is not None for name in
            ("hidden", "grid", "modes", "steps", "input_radius", "output_neighbors"))):
        raise ValueError("A checkpoint already contains its configuration.")
    config = model_config(args)
    config.feedback = config.feedback and not args.no_feedback
    config.surface_only = config.surface_only or args.surface_only
    saved = None
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
        config = Config(**saved["config"])
        if args.no_feedback:
            config.feedback = False
        if args.surface_only and not config.surface_only:
            raise ValueError("Train a separate surface model before evaluating its checkpoint.")
    model = FloodSurrogate(config).to(args.device)
    if saved:
        model.load_state_dict(saved["model"])
    geometry = model.prepare_geometry(data["mesh_xy"].cpu().numpy(), data["manhole_to_mesh"].cpu().numpy())
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    losses = []
    model.train()
    for epoch in range(args.epochs):
        optimizer.zero_grad()
        output = predict(model, data)
        terms = []
        for key, prediction in output.items():
            target_name = "target_" + key[-2:]
            if target_name not in data or data[target_name].shape != prediction.shape:
                raise ValueError("Training requires aligned targets for every predicted output.")
            if not torch.isfinite(data[target_name]).all():
                raise ValueError("Training targets should be finite.")
            terms.append(torch.mean((prediction - data[target_name]) ** 2))
        loss = sum(terms)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    torch.save({"config": asdict(config), "model": model.state_dict()}, args.output / "checkpoint.pt")
    model.eval()
    with torch.no_grad():
        output = predict(model, data)
    np.savez(args.output / "prediction.npz", **{k: v.cpu().numpy() for k, v in output.items()})
    from plot_results import plot_comparisons
    figures = plot_comparisons(args.event, args.output / "prediction.npz", args.output)
    report = {"figures": figures, "epochs": args.epochs,
              "evaluation_scope": "Same event used for fitting" if args.epochs else "Prediction from supplied inputs",
              "geometry": geometry, "training_losses": losses, "device": args.device,
              "purpose": "Software execution demonstration", "config": asdict(config)}
    (args.output / "run.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"output": str(args.output), "epochs": args.epochs, "figures": figures}))


if __name__ == "__main__":
    main()
