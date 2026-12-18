# PokeRTrace

Capture, processing and native dataset tools for **Evolving Gaussian Subspace: Physics-Based Deformation Reconstruction with Adaptive Skinning Weights**.

[Paper](https://arxiv.org/abs/2612.14247) · [Processed dataset](https://huggingface.co/datasets/Ruihan28/PokeRTrace) · [Simulation](https://github.com/yoharol/EvolvingGaussianSubspace)

**First release 0.1.0:** CPU dataset readers/validation and the extracted research pipeline. The 14 processed takes preserve all original scientific file hashes. Fresh hardware acceptance is pending a separate lab session; GPU tracking/solver replay and complete demo preprocessing are not certified by this release.

## Install and inspect data

Python 3.10+; the base reader needs no ROS, GPU, RealSense, Open3D, or model downloads.

```bash
pip install '.[hub]'
pokertrace download BrownSandwich/take1 --revision 82cecca98977569ea316c3486ff6710b89ee22be --output ./data
pokertrace list ./data
pokertrace inspect ./data BrownSandwich/take1
pokertrace validate ./data BrownSandwich/take1
```

Use the immutable dataset revision from `release_lock.json`. The catalog lists all 14 takes; a selective download contains only the requested take's payload. Validating other takes requires downloading them too.

```python
from pokertrace import read_take
capture = read_take('data', 'BrownSandwich/take1')
force = capture.force                 # dict of aligned numeric CSV columns; NaNs preserved
with capture.open_tracking() as h5:   # lazy HDF5 access; closes at end of block
    point_ids = h5['point_id'][()]
xyz, valid = capture.valid_xyz()      # metres; missing 3D stays NaN
```

See [native conventions](docs/dataset_contract.md), [examples](examples), and [release status](docs/release_status.md). Use `point_id` and matching template identity for cross-take joins; selected row indices are not correspondences. The HF table is discoverable metadata, not automatic parsing of nested HDF5/mesh packages.

## Processing and collection

The original numerical implementations live under `src/pokertrace/_pipeline/scripts/` with their relative helper layout preserved. CLI adapters include `export`, `refuse`, `prepare-template`, `track`, `triangulate`, `select`, and `package`. `pokertrace <command> --help` exposes existing flags in the selected processing environment. Historical script paths can be invoked beneath that directory; a wholesale algorithm/ROS migration is intentionally outside this first release.

See [installation boundaries](docs/installation.md), [processing](docs/processing.md), and [hardware](docs/hardware.md). Paper object/take configurations are under `configs/paper/`; they are evidence-backed starting points with explicit missing provenance, not certified full command transcripts. Never apply a historical geometry/calibration to a new physical setup without checking it.

Capture and GPU processing use separate environments. `POKERTRACE_PROCESSING_PYTHON` selects the interpreter for optional CLI tools. Do not install ROS Noetic packages into the Python 3.10 reader environment. No command starts devices merely by importing the reader.

## Paper roles and quality

BrownSandwich/CheeseBlock fit take1 and validate take2; YellowPuff fits take2 and validates take1. Octopus and BreadLoaf have one capture. Kiwi_Sitting/Lying are additional configurations of one physical plush; each fits take1 and validates take2. Cow fits take3 and validates take2; take1 is excluded. Default catalogs omit superseded experiments.

Force exports are ~9.2–9.35 Hz recorder rows using latest sensor values, not verified independent 100 Hz logs. Templates have synthesized bottom geometry but are not watertight. The rig STL is the AprilTag support in mm. Cow take3 retains its historical circular-envelope failure and separately accepted polygon evidence. See per-take dataset caveats.

## License and attribution

Owned code: [MIT](LICENSE). Owned documentation/data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party terms remain separate; unknown licenses are unassigned. [Attribution](docs/third_party_references.md) includes [taojin-6/camera_calibration](https://github.com/taojin-6/camera_calibration), [CoTracker](https://github.com/facebookresearch/co-tracker) (CC BY-NC 4.0), SAM2, RealSense and bundled viewer sources. No model weights or vendor server binaries are included.

Capture/collection: Ruihan Gao. Simulation/curation: Yuhan Wu. Cite the [paper](https://arxiv.org/abs/2612.14247); see CITATION.cff.
