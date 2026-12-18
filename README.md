# PokeRTrace

***Capture, process, and explore real-world deformation observations.***

[![Paper](https://img.shields.io/badge/arXiv-2612.14247-b5212f?logo=arxiv)](https://arxiv.org/abs/2612.14247)
[![Project page](https://img.shields.io/badge/Website-Project%20Page-0369a1?logo=googlechrome&logoColor=white)](https://yoharol.github.io/EvolvingGaussianSubspace/)
[![Dataset](https://img.shields.io/badge/Dataset-PokeRTrace-15803d?logo=huggingface)](https://huggingface.co/datasets/Ruihan28/PokeRTrace)
[![Release](https://img.shields.io/badge/Code-v0.1.0-6366f1?logo=github)](https://github.com/RuihanGao/PokeRTrace_setup/releases/tag/v0.1.0)
[![Simulation](https://img.shields.io/badge/Code-Simulation-475569?logo=github)](https://github.com/yoharol/EvolvingGaussianSubspace)

**PokeRTrace records how soft objects deform under a measured poke.** Three calibrated cameras observe the object and an AprilTag-equipped probe while a tactile sensor measures contact forces. The processing pipeline combines camera calibration, probe poses, registered object geometry, and surface tracking into aligned observations for physics-based deformation reconstruction.

This repository provides the capture/processing tools and lightweight readers for **14 released takes across eight object configurations**. Each take includes three-view video, force and pose records, camera calibration, a rest template, surface tracks, and documented quality checks. The [Evolving Gaussian Subspace solver](https://github.com/yoharol/EvolvingGaussianSubspace) uses these observations for material fitting and deformation prediction.

[![PokeRTrace capture setup, tactile probe with AprilTags, and five core objects](docs/assets/pokertrace_capture.png)](https://yoharol.github.io/EvolvingGaussianSubspace/)

*Three-camera capture setup, instrumented handheld probe, and five core objects. The released dataset also includes Kiwi sitting/lying configurations and Cow. Figure from the [companion project](https://github.com/yoharol/EvolvingGaussianSubspace/blob/main/docs/assets/pokertrace_capture.png).*

[Quickstart](#quickstart) · [Use the data](#use-the-data) · [Processing and collection](#processing-and-collection) · [Code map](#where-to-find-the-code) · [Credits](#credits-and-licensing)

## Quickstart

### Download and read one take on CPU

Use **Python 3.10 or newer**. These commands need no GPU, camera, ROS, or model weights.

```bash
# Install the released reader in a new environment.
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'pokertrace[hub] @ https://github.com/RuihanGao/PokeRTrace_setup/releases/download/v0.1.0/pokertrace-0.1.0-py3-none-any.whl'

# Download BrownSandwich/take1 from the immutable paper dataset revision.
pokertrace download BrownSandwich/take1 \
  --revision 28d5a7cc31a13ea7b4b67b449db2e9d0e0174c1d \
  --output ./pokertrace-data

# Inspect the take metadata.
pokertrace inspect ./pokertrace-data BrownSandwich/take1
```

The take is saved under `pokertrace-data/objects/BrownSandwich/take1/`. Continue below to read its force records, inspect tracks or plot an example.

Run `pokertrace list ./pokertrace-data` to see all 14 catalog entries and their roles. Repeat the download command with another take ID to retrieve it. [Version pins](release_lock.json) identify code, dataset and schema releases.

## Use the data

### Read forces and tracks in Python

```python
from pokertrace import read_take

capture = read_take("pokertrace-data", "BrownSandwich/take1", verify=False)
force = capture.force                         # Numeric CSV columns; forces in N
print(capture.metadata["paper_role"])
print(force["fx"].shape)

with capture.open_tracking() as tracks:        # Lazy HDF5 access
    point_ids = tracks["point_id"][()]

xyz, valid = capture.valid_xyz()               # World coordinates in metres
                                              # Missing 3D remains NaN
```

### Plot force and inspect tracking

Use **Git 2.30+** to clone this SHA-256 repository and use the example scripts. Run the following from its root, with the reader environment active:

```bash
git clone https://github.com/RuihanGao/PokeRTrace_setup.git
cd PokeRTrace_setup
python -m pip install '.[visualization]'

# Point this at the dataset directory created above.
DATASET_ROOT=../pokertrace-data
python examples/inspect_take.py "$DATASET_ROOT" BrownSandwich/take1
python examples/plot_force.py "$DATASET_ROOT" BrownSandwich/take1 force.png
```

Open `force.png` to see world-frame force components against elapsed recorder time. The [tracking overlay example](examples/overlay_tracks.py) overlays 2D tracks and projected 3D points on a camera frame. The [paired-take example](examples/compare_pair.py) joins selected tracks by candidate ID after checking template identity. Use candidate point IDs to match tracks across takes.

### What each take contains

| Directory | Contents |
| --- | --- |
| `videos/` | Three rectified MP4s and their recorder timestamps |
| `rig/` | Probe poses, force/contact records, and support CAD |
| `calibration/` | Camera parameters and transforms |
| `scene/` | Indexed rest template and associated masks/anchors |
| `tracking/` | Candidate points, selected tracks, visibility and triangulated positions |
| Take metadata | Public identity, paper role, provenance, validation and caveats |

See the [native data contract](docs/dataset_contract.md) for array axes, units, frame conventions, missing data and geometry provenance. Hugging Face's browseable take table is metadata; use these readers for the native HDF5/CSV/OBJ/MP4 payloads.

### Paper roles

| Configuration | Fit | Validate | Scope |
| --- | --- | --- | --- |
| BrownSandwich | take1 | take2 | Paper pair |
| CheeseBlock | take1 | take2 | Paper pair |
| YellowPuff | take2 | take1 | Paper pair |
| Octopus | — | — | Single capture: take1 |
| BreadLoaf | — | — | Single capture: take1 |
| Kiwi_Sitting | take1 | take2 | Additional qualitative pair |
| Kiwi_Lying | take1 | take2 | Additional qualitative pair |
| Cow | take3 | take2 | Additional qualitative pair; take1 excluded |

The two Kiwi configurations use the same physical plush.

## Processing and collection

Choose the guide that matches your task:

| Goal | Start here | Environment |
| --- | --- | --- |
| Read or validate released observations | [Quickstart](#quickstart), [data contract](docs/dataset_contract.md) | Python 3.10+, CPU |
| Process recorded observations | [Processing guide](docs/processing.md), [per-take configurations](configs/paper/) | Separate processing environment; GPU for tracking/segmentation |
| Collect new observations | [Hardware and lab acceptance](docs/hardware.md) | Ubuntu 20.04 / ROS Noetic / Python 3.8 acquisition stack |
| Fit material parameters or predict deformation | [Solver quickstart](https://github.com/yoharol/EvolvingGaussianSubspace#quickstart-brownsandwich-fit--independent-take2-prediction) | Solver's CUDA environment and preprocessed demo |

The [installation guide](docs/installation.md) separates these dependencies. `POKERTRACE_PROCESSING_PYTHON` selects the interpreter used by optional processing CLI adapters. The adapters include `export`, `refuse`, `prepare-template`, `track`, `triangulate`, `select`, and `package`; run `pokertrace <command> --help` inside the prepared processing environment for its inputs.

The [paper configurations](configs/paper/) provide starting parameters for each take. The dataset supplies processed observations. To run material fitting and prediction, use the companion repository’s prepared BrownSandwich demo and its embedded solver settings.

For new collection, follow the hardware guide to set camera serials, sensor endpoints, geometry and calibration, then record into a new session directory. A lab smoke test of the cleaned capture release is scheduled after the operator returns.

## Where to find the code

| Component | Location |
| --- | --- |
| CPU readers, downloads and validation | [Native I/O](src/pokertrace/io/) · [CLI](src/pokertrace/cli.py) |
| Camera calibration and rig pose estimation | [Calibration](src/pokertrace/_pipeline/scripts/camera_calibration/) · [Rig tracking](src/pokertrace/_pipeline/scripts/rig_tracking/) |
| Tactile acquisition and aligned exports | [Tactile sensor](src/pokertrace/_pipeline/scripts/tactile_sensor/) · [Multimodal export](src/pokertrace/_pipeline/scripts/multimodal_sync/) |
| Template preparation and surface tracking | [Scene mesh](src/pokertrace/_pipeline/scripts/scene_mesh/) · [Sparse tracking](src/pokertrace/_pipeline/scripts/sparse_tracking/) |
| Capture quality checks | [Capture gates](src/pokertrace/_pipeline/scripts/capture_gates/) |
| ROS interfaces, recipes and dependency pins | [ROS packages](ros/) · [Paper configs](configs/paper/) · [Dependency lock](dependencies.lock.json) |

For reader development, install `python -m pip install -e '.[hub,test]'` from the checkout and run `python -m pytest -q tests`.

Optional data validation checks file hashes, dimensions and timeline alignment:

```bash
pokertrace validate ./pokertrace-data BrownSandwich/take1
```

The Python reader accepts `verify=True` to run the same validation when opening a take.

## Credits and licensing

PokeRTrace accompanies **Evolving Gaussian Subspace: Physics-Based Deformation Reconstruction with Adaptive Skinning Weights**, by Yuhan Wu\*, Ruihan Gao\*, Yiyi Cai, Minchen Li, and Nobuyuki Umetani (\*equal contribution). Ruihan Gao handled hardware setup, capture and collection; Yuhan Wu released the simulation implementation and curated paper dataset.

We build on [taojin-6/camera_calibration](https://github.com/taojin-6/camera_calibration), [CoTracker](https://github.com/facebookresearch/co-tracker), SAM2, Intel RealSense and the viewer libraries listed in [third-party references](docs/third_party_references.md).

Owned code uses [MIT](LICENSE); owned documentation and data use [CC BY 4.0](LICENSE-docs). Third-party terms remain separate, including CoTracker's CC BY-NC 4.0 license. See [third-party notices](THIRD_PARTY_NOTICES.md).

```bibtex
@misc{wu2026evolving,
  title = {Evolving Gaussian Subspace: Physics-Based Deformation Reconstruction with Adaptive Skinning Weights},
  author = {Wu, Yuhan and Gao, Ruihan and Cai, Yiyi and Li, Minchen and Umetani, Nobuyuki},
  year = {2026},
  eprint = {2612.14247},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2612.14247}
}
```
