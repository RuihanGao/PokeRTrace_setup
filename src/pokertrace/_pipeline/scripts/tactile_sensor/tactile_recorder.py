"""Buffer /tactile/sensor_data samples and export them to a single .npz per recording session.

Per Phase 3's finding of a real, stable per-taxel bias drift, this also subtracts a fresh
at-rest offset -- measured from the first `baseline_duration` seconds of the *same* recording,
not the Phase 1 fixture -- rather than exporting raw force alone. Used by record_tactile.py
(Phase 4); reuses baseline_stats.compute_baseline_stats as the single source of truth for the
mean computation (same as Phase 3's log_baseline.py).
"""
import numpy as np

import baseline_stats

TAXEL_COUNT = 4
AXES_PER_TAXEL = 3


class TactileRecorder:
    def __init__(self, baseline_duration=2.0):
        """baseline_duration: seconds from the first sample's timestamp to treat as an at-rest
        window for computing the offset. Pass 0.0 to skip offset correction (offset = zeros).
        """
        self.baseline_duration = baseline_duration
        self._t = []
        self._message = []
        self._forces = []
        self._baseline_forces = []
        self._first_t = None

    def __len__(self):
        return len(self._forces)

    def add_message(self, t, message, calibrated):
        forces = np.asarray(calibrated, dtype=np.float32)
        expected_len = TAXEL_COUNT * AXES_PER_TAXEL
        if forces.size != expected_len:
            raise ValueError(f"expected {expected_len} calibrated values, got {forces.size}")
        forces = forces.reshape(TAXEL_COUNT, AXES_PER_TAXEL)

        if self._first_t is None:
            self._first_t = t
        if t - self._first_t < self.baseline_duration:
            self._baseline_forces.append(forces)

        self._t.append(t)
        self._message.append(message)
        self._forces.append(forces)

    def compute_offset(self):
        if not self._baseline_forces:
            return np.zeros((TAXEL_COUNT, AXES_PER_TAXEL), dtype=np.float32)
        return baseline_stats.compute_baseline_stats(np.stack(self._baseline_forces))["mean"]

    def export(self, path):
        if len(self) == 0:
            raise ValueError("no samples recorded -- nothing to export")

        t = np.array(self._t, dtype=np.float64)
        message = np.array(self._message, dtype=np.int32)
        forces_raw = np.stack(self._forces).astype(np.float32)
        offset = self.compute_offset()
        forces_corrected = forces_raw - offset

        np.savez(path, t=t, message=message, forces_raw=forces_raw,
                  forces_corrected=forces_corrected, offset=offset)
