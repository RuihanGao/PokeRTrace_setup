# Installation boundaries

Source checkouts require **Git 2.30+** because this repository uses SHA-256 object IDs. Git 2.56.1 is tested. Installing the release wheel requires no Git. Original SHA-1 commits are preserved in [the original-history bundle](https://github.com/RuihanGao/PokeRTrace_setup/releases/download/v0.1.0/PokeRTrace-sha1-history.bundle); [commit mapping](../provenance/git_object_migration.json) links equivalent history.

Base reader (tested separately): Python 3.10+, NumPy, h5py and jsonschema. Install with `pip install .`; `.[hub]` adds selective Hub downloads. No GPU/hardware module is imported by `pokertrace`.

Offline geometry/processing: `pip install '.[processing]'`. Preserve Open3D 0.19.0 indexed mesh behavior; raw OBJ vertex indexing may differ after the historical loader merges vertices. Optional `.[visualization]` adds plotting/video inspection. Do not mix `opencv-python-headless` and `opencv-contrib-python` in one environment; the acquisition/calibration tools need contrib ArUco support.

GPU: use a separate environment with the observed Torch 2.5.1 / matching torchvision and pinned CoTracker/SAM2 source/checkpoints in `dependencies.lock.json`. These are observed identities, not recovered historical execution locks. CoTracker CC BY-NC 4.0 and SAM2 Apache/BSD notices remain applicable. No weights are vendored. `POKERTRACE_COTRACKER_CHECKPOINT`, `POKERTRACE_SAM2_CHECKPOINT` and `POKERTRACE_SAM2_PYTHON` select explicit local artifacts. Verify their SHA-256 against the lock before use.

Hardware: retain the Ubuntu 20.04 / ROS Noetic / Python 3.8 acquisition stack with Intel RealSense ROS 2.3.2 source pin recorded in the dependency lock. Build `ros/multi_camera_package` and `ros/xela_msgs` in a separate catkin workspace with the pinned wrapper; vendor XELA server software is installed separately. Do not perform a ROS migration or install the Python 3.10 reader into ROS's Python environment. Optional source scripts remain Python 3.8-compatible and may be invoked directly from the checkout.

Set `POKERTRACE_PROCESSING_PYTHON` to the appropriate interpreter before using optional CLI adapters. Set `POKERTRACE_CALIB_DIR` to an explicit session calibration snapshot for pipeline tools which load per-camera JSON. Source scripts retain relative helper imports inside the installed `_pipeline` directory; working observation directories and output destinations must be explicit. Historical helper defaults are compatibility behavior, not a current lab setup profile. Use the reviewed paper configs and fresh measured profiles rather than invoking research scripts with no arguments.

Release status distinguishes CPU-tested functionality, offline processing replay, and pending GPU/hardware acceptance. See `release_status.md` and the published reports.
