# GNN and GINO coupled flood model

A reference implementation with three core modules:

- **GNN:** Encodes drainage nodes and pipes, then updates node features through graph message passing.
- **GINO:** Maps irregular mesh features to a latent grid, processes them with Fourier layers, and maps them back to the mesh.
- **Coupling:** Transfers drainage features to mapped surface cells and feeds decoded surface features back into drainage nodes.

## Run the demonstration

Use Python 3.11 and a CUDA enabled GPU. The tested PyTorch version is 2.4.0.

    python -m pip install -r requirements.txt
    python -B run.py

This trains one synthetic event and writes results to results/demo.
The example contains 340 triangular cells, 11 drainage nodes, and 12 prediction steps.
Reference targets are random synthetic values; the figures show the fit to the same training event.

| Output | Contents |
| --- | --- |
| checkpoint.pt | Model weights and settings |
| prediction.npz | Drainage and surface predictions |
| run.json | Settings and training record |
| surface_comparison.png | Predicted and reference surface maps with manhole markers |
| scatter_comparison.png | 1D scatter and 2D density colored scatter |

Scatter axes and the relative density scale range from zero to one. Error metrics use all original values.

To predict with saved weights:

    python -B run.py --event examples/synthetic.npz --checkpoint results/demo/checkpoint.pt --output results/predict

## Files

| File | Purpose |
| --- | --- |
| model.py | GNN, GINO, coupling, and output heads |
| run.py | Single event demonstration and prediction |
| train_events.py | Training, validation, and testing across multiple events |
| plot_results.py | Comparison figures |
| requirements.txt | Dependencies |
| examples/synthetic.npz | Synthetic input example |

## Input format

Each event is an NPZ file. N denotes drainage nodes, M surface cells, E directed pipe edges, V mesh vertices, and T future steps.

| Array | Shape | Contents |
| --- | --- | --- |
| mesh_xy | M × 2 | Cell center coordinates in meters |
| manhole_to_mesh | N | Mapped cell index; negative one indicates an unmapped node |
| node_initial | N × 1 | Initial drainage state |
| edge_index | 2 × E | Source and destination node indices |
| edge_attributes | E × 4 | Pipe capacity, slope, length, width |
| surface_initial | M × 5 | Initial depth, elevation, roughness, infiltration, building indicator |
| rainfall | T + 1 | Prepared initial and future rainfall forcing |
| target_1d | T × N | Drainage reference targets |
| target_2d | T × M | Surface reference targets |
| vertices | V × 2 | Optional coordinates for plotting |
| triangles | M × 3 | Optional vertex indices, ordered like mesh_xy |

Use float32 features and int64 indices. Training uses reference targets; prediction uses input arrays.
Keep node and mesh identifiers aligned. Determine hydraulic normalization statistics from training events and retain them to recover values in meters.

Study design storm inputs use five minute steps. The default head supports up to 48 future steps.
For study rainfall preparation, sum the one minute intensity samples in each five minute window, then apply log(1 + p / 0.01) / 10.
Here p is that intensity sum in millimeters per hour. Supply the transformed sequence as rainfall.

## Train with your own events

Use run.py for the bundled demonstration and train_events.py for separate training, validation, and test events.
All events share the same mesh coordinates and node mapping.

    python -B train_events.py runs/study --train prepared/train1.npz prepared/train2.npz --validation prepared/validation.npz --test prepared/test.npz --learning-rate 0.0005

Validation uses the combined 1D and 2D mean squared error. The selected model is evaluated on the test events.
Outputs are best.pt and evaluation.json.
Optional Boolean valid_1d and valid_2d arrays identify valid target positions.

## Study training and demonstration settings

Model defaults are defined in model.py: width 64, latent grid 256, 128 Fourier modes, input radius 0.025, and four output neighbors.
The demonstration uses width 32, grid 32, eight modes, and radius 0.15. Checkpoints store these settings automatically.

The bundled demonstration runs for 1000 epochs. The multi event program uses combined validation loss.

## Data sources

| Data | Provider and website |
| --- | --- |
| DEM | Hong Kong Lands Department; [Lands Department website](https://www.landsd.gov.hk/) |
| Building footprints | Hong Kong Lands Department; [Building dataset on DATA.GOV.HK](https://data.gov.hk/en-data/dataset/hk-landsd-openmap-landsd-building) |
| Drainage pipes and records | Hong Kong Drainage Services Department; [Access to Information service](https://www.dsd.gov.hk/EN/Code_on_Access_to_Information/Our_Access_to_Information_Officer/index.html) |
| Habitat map | Agriculture, Fisheries and Conservation Department; [Territory-wide Terrestrial Habitat Map of Hong Kong on the CSDI Portal](https://portal.csdi.gov.hk/csdi-webpage/dataset/afcd_rcd_1639382960762_55768) |

The study DEM was obtained from the Hong Kong Lands Department.
Availability and permitted use follow the respective providers' terms.
