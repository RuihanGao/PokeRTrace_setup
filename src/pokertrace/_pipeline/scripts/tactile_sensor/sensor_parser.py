"""Parse xela_server websocket JSON messages into per-taxel force arrays.

Reused by the ROS bridge node (Phase 2) and the exporter (Phase 4) -- keep this the single
place that knows the wire format.
"""
import json

import numpy as np

SENSOR_ID = "1"
TAXEL_COUNT = 4
AXES_PER_TAXEL = 3


def parse_sensor_message(json_str):
    """Parse one xela_server websocket message (welcome or routine; both carry full sensor data).

    Returns a dict with:
      - "sensor_time": the sensor's own per-sample UNIX timestamp (data["1"]["time"]). Use this
        for sync -- the outer "time"/"sendtime" fields rebroadcast the last cached sample at
        ~70-100 Hz even between real updates, so they don't reflect when the sample was taken.
      - "forces": (4, 3) float32 array, taxel x (Fx, Fy, Fz), reshaped from the flat
        "calibrated" 12-vector. The uSPa22 module is 3DOF force-only; there is no torque channel.
    """
    data = json.loads(json_str)
    sensor = data[SENSOR_ID]
    calibrated = sensor["calibrated"]
    expected_len = TAXEL_COUNT * AXES_PER_TAXEL
    if len(calibrated) != expected_len:
        raise ValueError(f"expected {expected_len} calibrated values, got {len(calibrated)}")
    forces = np.array(calibrated, dtype=np.float32).reshape(TAXEL_COUNT, AXES_PER_TAXEL)
    return {"sensor_time": sensor["time"], "forces": forces}
