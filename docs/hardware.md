# Hardware collection and later lab acceptance

**Not hardware-accepted after cleanup.** No cameras, ROS acquisition or tactile recording were run for this release. Physical acceptance is scheduled after the operator returns from vacation. Offline reader/processing tests do not certify device access, calibration or force-axis alignment.

Historical setup: three Intel RealSense D415 cameras, fixed reference board, an AprilTag support rig, an XELA tactile sensor/probe and an acquisition workstation. D415 cameras have rolling shutters and no IMU. Record current firmware, serials, USB topology, sensor identity and geometry measurements in your private setup profile. Camera-optical world coordinates are not a gravity frame.

One process must own each camera: do not run the RealSense ROS camera launch and the direct capture loop simultaneously. Supply serials and calibration explicitly; ROS launch files no longer embed operator serial defaults. Vendor interfaces and server authentication stay private.

Before collecting new data:

1. Inspect mounting, board, optics, probe geometry and USB bandwidth. Perform fresh setup/calibration/scale checks; do not silently replace historical calibration files.
2. Validate the geometry JSON's measurement chain and sensor frame. Independent sensor-axis validation remains required where the old data inherited identity rotation.
3. Set vendor `XELA_SERVER_BIN`, `XELA_CONFIG` and endpoint/port in private configuration. Never commit license keys or server bundles. Test sensor baseline and timestamp behavior; force data are latest samples, not hardware-synchronized readings.
4. Use a new recording destination, explicit serials, extrinsics, calibration directory and geometry profile. `pokertrace record` requires these inputs; it delegates to the separate ROS interpreter selected by `POKERTRACE_PROCESSING_PYTHON`.
5. Record a short stationary baseline, controlled contact and release; close normally. Verify counts, monotonic timestamps, pose gaps, images/depth, force sign, complete metadata and restart/collision behavior.
6. Run the existing physical gates with current measured object extent. Keep failed criteria and accepted exceptions separate; the Cow polygon diagnostic does not replace the historical circle gate.

A typical command in the prepared ROS environment is:

```bash
python src/pokertrace/_pipeline/scripts/rig_tracking/rig_fusion_live.py \
  --record --serials CAM_A CAM_B CAM_C --world-serial CAM_A \
  --extrinsics /private/setup/extrinsics.json --calib-dir /private/setup/intrinsics \
  --geometry-config /private/setup/geometry.json --output /private/captures/NEW_SESSION
```

Do not run this command merely to inspect a downloaded dataset. Store raw observations outside Git and back them up independently. Preserve session metadata/calibration/geometry and the exact public pipeline commit.

Printable board artwork is retained under `_pipeline/scripts/camera_calibration/data/`. CAD author/license information remains unassigned where unknown; no standalone unresolved CAD asset was newly added to the code release. The unchanged historical support CAD remains part of each released scientific package with its license scope documented separately.
