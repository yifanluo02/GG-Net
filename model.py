"""Public reference implementation of the graph and geometry architecture."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    node_features: int = 1
    surface_features: int = 5
    edge_features: int = 4
    hidden: int = 64
    graph_layers: int = 6
    operator_layers: int = 4
    grid: int = 256
    modes: int = 128
    steps: int = 48
    input_radius: float = 0.025
    output_neighbors: int = 4
    feedback: bool = True
    chunk: int = 16384
    input_sample_limit: int = 200000
    geometry_pair_chunk: int = 65536
    geometry_seed: int = 0
    surface_only: bool = False
    input_reduction: str = "mean"
    output_reduction: str = "sum"
    padding_fraction: float = 0.01


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))


class GraphLayer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.message = mlp(3 * hidden, hidden, hidden)
        self.update = mlp(2 * hidden, hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, nodes, edges, edge_index):
        source, destination = edge_index
        messages = self.message(torch.cat([nodes[source], nodes[destination], edges], -1))
        aggregate = torch.zeros_like(nodes).index_add(0, destination, messages)
        count = torch.bincount(destination, minlength=len(nodes)).clamp_min(1).to(nodes.dtype)
        return self.norm(nodes + self.update(torch.cat([nodes, aggregate / count[:, None]], -1)))


class GeometryOperator(nn.Module):
    def __init__(self, hidden, reduction, pair_chunk):
        super().__init__()
        if reduction not in ("mean", "sum"):
            raise ValueError("Unknown neighbor reduction.")
        self.reduction = reduction
        self.pair_chunk = pair_chunk
        self.kernel = mlp(4, hidden, hidden)
        self.values = nn.Linear(hidden, hidden, bias=False)

    def forward(self, features, source_coords, query_coords, source_index, query_index):
        result = features.new_zeros((len(query_coords), features.shape[-1]))
        for start in range(0, len(source_index), self.pair_chunk):
            stop = min(start + self.pair_chunk, len(source_index))
            sources = source_index[start:stop]
            queries = query_index[start:stop]
            geometry = torch.cat([source_coords[sources], query_coords[queries]], -1)
            messages = self.kernel(geometry) * self.values(features[sources])
            result.index_add_(0, queries, messages)
        if self.reduction == "mean":
            count = torch.bincount(query_index, minlength=len(query_coords)).clamp_min(1)
            result = result / count[:, None]
        return result



class FourierLayer(nn.Module):
    def __init__(self, hidden, modes):
        super().__init__()
        self.modes = modes
        self.weights = nn.Parameter(
            torch.randn(hidden, hidden, modes, modes // 2 + 1, dtype=torch.cfloat) / hidden
        )
        self.local = nn.Conv2d(hidden, hidden, 1)

    def forward(self, values):
        spectrum = torch.fft.fftshift(torch.fft.rfft2(values), dim=-2)
        output = torch.zeros_like(spectrum)
        start = values.shape[-2] // 2 - self.modes // 2
        stop = start + self.modes
        retained_y = self.modes // 2 + 1
        output[:, :, start:stop, :retained_y] = torch.einsum(
            "bixy,ioxy->boxy", spectrum[:, :, start:stop, :retained_y], self.weights
        )
        spatial = torch.fft.irfft2(
            torch.fft.ifftshift(output, dim=-2), s=values.shape[-2:]
        )
        return F.gelu(spatial + self.local(values))


class FloodSurrogate(nn.Module):
    """Predict all future steps and feed surface representations into drainage."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        c = config
        if min(c.node_features, c.surface_features, c.edge_features, c.hidden, c.steps, c.chunk, c.input_sample_limit, c.geometry_pair_chunk) < 1:
            raise ValueError("Feature counts, sequence length and chunk size should be positive.")
        if c.graph_layers < 0 or c.operator_layers < 1 or c.padding_fraction < 0:
            raise ValueError("Invalid architecture configuration.")
        if c.grid < 2 or not 0 < c.modes <= c.grid:
            raise ValueError("Fourier modes must fit the latent grid.")
        if not 0 < c.output_neighbors <= c.grid ** 2 or c.input_radius <= 0:
            raise ValueError("Invalid geometry neighborhood configuration.")
        self.node_encoder = mlp(c.node_features + c.steps + 1, c.hidden, c.hidden)
        self.edge_encoder = mlp(c.edge_features, c.hidden, c.hidden)
        self.surface_encoder = mlp(c.surface_features + 1 + c.hidden, c.hidden, c.hidden)
        self.graph = nn.ModuleList([GraphLayer(c.hidden) for _ in range(c.graph_layers)])
        self.to_surface = nn.Linear(c.hidden, c.hidden, bias=False)
        self.input_gno = GeometryOperator(c.hidden, c.input_reduction, c.geometry_pair_chunk)
        self.fourier = nn.ModuleList([FourierLayer(c.hidden, c.modes) for _ in range(c.operator_layers)])
        self.output_gno = GeometryOperator(c.hidden, c.output_reduction, c.geometry_pair_chunk)
        self.to_drainage = mlp(c.hidden, c.hidden, c.hidden)
        self.feedback_norm = nn.LayerNorm(c.hidden)
        self.surface_head = nn.Linear(c.hidden, c.steps)
        self.drainage_head = nn.Linear(c.hidden, c.steps)

    def prepare_geometry(self, mesh_xy, manhole_to_mesh):
        """Build geometry neighborhoods from mesh coordinates and node mappings."""
        xy = np.asarray(mesh_xy, dtype=np.float64)
        mapping = np.asarray(manhole_to_mesh)
        if mapping.ndim != 1 or mapping.dtype.kind not in "iu":
            raise ValueError("Mapping should be a vector of integer mesh indices.")
        mapping = mapping.astype(np.int64)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) == 0 or not np.isfinite(xy).all():
            raise ValueError("mesh_xy must contain finite planar coordinates.")
        if ((mapping < -1) | (mapping >= len(xy))).any():
            raise ValueError("Mapping values must be mesh indices or -1.")
        lower, upper = xy.min(0), xy.max(0)
        padding = max(float((upper - lower).max()), 1e-6) * self.config.padding_fraction
        lower, upper = lower - padding, upper + padding
        span = np.maximum(upper - lower, 1e-6)
        normalized = 2 * (xy - lower) / span - 1
        axis = np.linspace(-1, 1, self.config.grid)
        grid = np.stack(np.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
        sample_count = min(len(xy), self.config.input_sample_limit)
        rng = np.random.default_rng(self.config.geometry_seed)
        required = np.empty(0, dtype=np.int64)
        if not self.config.surface_only:
            required = np.unique(mapping[mapping >= 0])
        if len(required) > sample_count:
            raise ValueError("Input sample limit is smaller than the number of mapped surface cells.")
        available = np.setdiff1d(np.arange(len(xy)), required, assume_unique=True)
        additional = rng.choice(available, sample_count - len(required), replace=False)
        sample_indices = np.sort(np.concatenate([required, additional]))
        sample_coords = normalized[sample_indices]
        neighbors = cKDTree(sample_coords).query_ball_point(grid, self.config.input_radius)
        counts = np.asarray([len(n) for n in neighbors], dtype=int)
        sources = np.concatenate(neighbors).astype(np.int64) if counts.sum() else np.empty(0, dtype=np.int64)
        queries = np.repeat(np.arange(len(grid)), counts)
        _, indices = cKDTree(grid).query(normalized, k=self.config.output_neighbors)
        indices = np.asarray(indices).reshape(len(xy), self.config.output_neighbors)
        values = {
            "mesh_xy": torch.tensor(normalized, dtype=torch.float32),
            "sample_indices": torch.tensor(sample_indices, dtype=torch.long),
            "sample_xy": torch.tensor(sample_coords, dtype=torch.float32),
            "grid_xy": torch.tensor(grid, dtype=torch.float32),
            "input_sources": torch.tensor(sources),
            "input_queries": torch.tensor(queries),
            "output_sources": torch.tensor(indices, dtype=torch.long),
            "mapping": torch.tensor(mapping, dtype=torch.long),
        }
        device = next(self.parameters()).device
        for name, tensor in values.items():
            self.register_buffer(name, tensor.to(device), persistent=False)
        return {"empty_input_queries": int((counts == 0).sum()), "input_pairs": int(counts.sum()), "sampled_input_cells": sample_count}

    def forward(self, node_initial, edge_index, edge_attributes, surface_initial, rainfall, valid_steps):
        c = self.config
        if not hasattr(self, "mapping"):
            raise RuntimeError("Call prepare_geometry before prediction.")
        if node_initial.shape != (len(self.mapping), c.node_features):
            raise ValueError("Node input shape differs from the configured schema.")
        if surface_initial.shape != (len(self.mesh_xy), c.surface_features):
            raise ValueError("Surface input shape differs from the configured schema.")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2 or edge_index.dtype != torch.long:
            raise ValueError("edge_index should be an int64 array with shape [2, E].")
        if edge_attributes.shape != (edge_index.shape[1], c.edge_features):
            raise ValueError("Edge attributes do not match edge count and feature count.")
        if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= len(node_initial)):
            raise ValueError("An edge refers to a missing node.")
        if not all(torch.isfinite(x).all() for x in (node_initial, edge_attributes, surface_initial, rainfall)):
            raise ValueError("All model features should be finite.")
        if rainfall.ndim != 1 or rainfall.numel() != valid_steps + 1 or not 1 <= valid_steps <= c.steps:
            raise ValueError("Provide initial plus future rainfall values within the trained horizon.")
        rain = F.pad(rainfall, (0, c.steps + 1 - rainfall.numel()))
        nodes = self.node_encoder(torch.cat([node_initial, rain.expand(len(node_initial), -1)], -1))
        edges = self.edge_encoder(edge_attributes)
        for layer in self.graph:
            nodes = layer(nodes, edges, edge_index)
        surface = surface_initial.new_zeros((len(surface_initial), c.hidden))
        valid = self.mapping >= 0
        mapped = self.mapping[valid]
        conditioning = torch.zeros_like(surface).index_add(0, mapped, self.to_surface(nodes[valid]))
        count = torch.bincount(mapped, minlength=len(surface)).clamp_min(1)
        conditioning = conditioning / count[:, None]
        if c.surface_only:
            conditioning = torch.zeros_like(conditioning)
        rain_total = rain.sum().expand(len(surface_initial), 1)
        surface = self.surface_encoder(torch.cat([surface_initial, rain_total, conditioning], -1))
        latent = self.input_gno(surface[self.sample_indices], self.sample_xy,
                               self.grid_xy, self.input_sources, self.input_queries)
        latent = latent.T.reshape(1, c.hidden, c.grid, c.grid)
        for layer in self.fourier:
            latent = layer(latent)
        latent = latent.reshape(c.hidden, -1).T
        decoded = []
        for start in range(0, len(surface), c.chunk):
            stop = min(start + c.chunk, len(surface))
            source = self.output_sources[start:stop].reshape(-1)
            query = torch.arange(stop - start, device=surface.device).repeat_interleave(c.output_neighbors)
            decoded.append(self.output_gno(latent, self.grid_xy, self.mesh_xy[start:stop], source, query))
        surface = torch.cat(decoded)
        if c.feedback and not c.surface_only:
            reverse = torch.zeros_like(nodes)
            reverse[valid] = self.to_drainage(surface[mapped])
            updated = self.feedback_norm(nodes + reverse)
            nodes = torch.where(valid[:, None], updated, nodes)
        result = {"depth_2d": self.surface_head(surface)[:, :valid_steps].T}
        if not c.surface_only:
            result["depth_1d"] = self.drainage_head(nodes)[:, :valid_steps].T
        return result
