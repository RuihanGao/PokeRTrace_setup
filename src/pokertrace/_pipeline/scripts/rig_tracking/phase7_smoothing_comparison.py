"""Phase 7 breakpoint (2026-08-24): joint multi-camera spatial fusion (doc
Section 1) + SE(3) RTS temporal smoothing (doc Section 2) compared against
raw / online-forward-only / Savitzky-Golay+SLERP baselines, on the same 3
diagnostic clips Phase 6 used (pose_jitter_breakpoint.py). Writes a results
table + plots to logs/20260824/.

Manual diagnostic/report tool, not unit-tested itself -- same precedent as
pose_jitter_breakpoint.py / bandwidth_check.py: no new reshape/parsing logic
beyond offline_refusion.py / rig_smoother_offline.py / savgol_slerp.py /
pose_metrics.py's already-tested pure functions, just orchestration +
matplotlib/text output.

Run from the repo root:
    python3 scripts/rig_tracking/phase7_smoothing_comparison.py
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import extrinsics_fit as ef
import offline_refusion as orf
import pose_metrics as pm
from rig_smoother_offline import online_and_smoothed_session
from savgol_slerp import savgol_slerp_smooth

SESSIONS = [
    ("static", "data/phase6_static_20260824"),
    ("known_motion", "data/phase6_known_motion_20260824"),
    ("poke", "scripts/rig_tracking/data/c9_poke_session_20260821_v2"),
]
KNOWN_LEG_DISTANCE_M = 0.15  # 15cm ruler, same as Phase 6's known-motion clip
WORLD_SERIAL = "104122064031"
OUTPUT_DIR = "logs/20260824"

# Measurement noise is set to the joint-fusion's own observed precision
# (~0.03-0.07mm translation, a few tenths of a degree rotation) in both
# tunings. Process noise (how fast real velocity is allowed to change) differs
# by clip: the static clip has ~zero real velocity, so a tight process noise
# gives the best noise-floor result; known_motion/poke have real, changing
# velocity, and a static-tuned process noise under-reacts to it (found
# empirically 2026-08-24: the tight tuning gave WORSE leg-distance/straightness
# error than doing nothing, i.e. than the raw fused signal, on known_motion) --
# same single-fixed-tuning-can't-cover-every-regime caveat rig_kalman.py's own
# header already flags. A real deployment would want per-session or
# innovation-adaptive tuning; picking between two fixed presets by clip type is
# this comparison's (documented) shortcut, not a claim that this is solved.
FILTER_KWARGS_BY_SESSION = {
    "static": dict(measurement_noise_pos=(7e-5) ** 2, measurement_noise_rot=np.radians(0.3) ** 2,
                    process_noise_vel_lin=1e-4, process_noise_vel_ang=1e-3),
    "known_motion": dict(measurement_noise_pos=(7e-5) ** 2, measurement_noise_rot=np.radians(0.3) ** 2,
                          process_noise_vel_lin=1e-2, process_noise_vel_ang=1e-1),
    "poke": dict(measurement_noise_pos=(7e-5) ** 2, measurement_noise_rot=np.radians(0.3) ** 2,
                 process_noise_vel_lin=1e-2, process_noise_vel_ang=1e-1),
}

METHODS = ("raw", "online", "smoothed", "savgol_slerp")


def load_timestamps(session_dir):
    timestamps = []
    with open(os.path.join(session_dir, "manifest.jsonl")) as f:
        for line in f:
            timestamps.append(json.loads(line)["t"])
    return timestamps


def run_all_methods(session_dir, filter_kwargs):
    """Returns {method: [(R, t) or None, ...]} for every method, all aligned
    to the same per-row index as the session's manifest."""
    fused = orf.fuse_session_joint(session_dir, world_serial=WORLD_SERIAL)
    raw = [None if f is None else (f["R"], f["t"]) for f in fused]
    timestamps = load_timestamps(session_dir)

    online, smoothed = online_and_smoothed_session(raw, timestamps, filter_kwargs=filter_kwargs)
    savgol = savgol_slerp_smooth(raw, window=15, polyorder=2)

    return {"raw": raw, "online": online, "smoothed": smoothed, "savgol_slerp": savgol}, timestamps


def translation_array(method_output):
    return np.array([m[1] for m in method_output if m is not None])


def rotation_list(method_output):
    return [m[0] for m in method_output if m is not None]


def static_metrics(results):
    """Residual std (translation mm, rotation deg) about the clip's own mean,
    per method -- the noise-floor comparison Phase 6/7 care about."""
    out = {}
    for method, output in results.items():
        t = translation_array(output)
        rots = rotation_list(output)
        R_mean = ef.average_rotations(rots)
        rot_dev_deg = np.array([ef.rotation_angle_deg(R_mean.T @ R) for R in rots])
        out[method] = {
            "trans_std_mm": (t.std(axis=0) * 1000).tolist(),
            "rot_std_deg": float(rot_dev_deg.std()),
        }
    return out


def known_motion_metrics(results):
    """Per-leg distance error (vs the known 15cm slide) and straightness
    residual, per method, using pose_metrics' zigzag segmentation. The motion
    axis is fit ONCE from the raw signal and reused for every method, so all
    methods are compared along the same physical direction -- fitting each
    method's own (noisier or smoother) axis separately would let the axis
    itself absorb some of what should show up as error."""
    axis, point = pm.fit_line(translation_array(results["raw"]))
    out = {}
    for method, output in results.items():
        t = translation_array(output)
        proj, perp = pm.project_onto_line(t, axis, point)
        turning_idx = pm.zigzag_turning_points(proj, min_amplitude=0.05)

        leg_distances_m = []
        for i in range(len(turning_idx) - 1):
            a, b = turning_idx[i], turning_idx[i + 1]
            leg_distances_m.append(abs(proj[b] - proj[a]))

        out[method] = {
            "leg_distance_errors_mm": [abs(d - KNOWN_LEG_DISTANCE_M) * 1000
                                        for d in leg_distances_m],
            "straightness_residual_mm": {
                "median": float(np.median(perp) * 1000), "max": float(np.max(perp) * 1000),
            },
        }
    return out


def lag_metrics(results, timestamps):
    """Cross-correlation lag (samples) of each smoothed method's dominant-axis
    translation signal against the raw (unsmoothed fused) signal -- an offline
    smoother should show ~0 lag, unlike online filtering."""
    raw_output = results["raw"]
    valid_idx = [i for i, m in enumerate(raw_output) if m is not None]
    raw_t = np.array([raw_output[i][1] for i in valid_idx])
    axis, point = pm.fit_line(raw_t)
    raw_proj, _ = pm.project_onto_line(raw_t, axis, point)

    dt_median = float(np.median(np.diff([timestamps[i] for i in valid_idx])))
    max_lag = max(1, int(round(2.0 / dt_median)))

    out = {}
    for method in ("online", "smoothed", "savgol_slerp"):
        output = results[method]
        # Only compare over indices where BOTH raw and this method have a value
        # (methods with gaps, e.g. savgol_slerp, may have fewer valid frames).
        common_idx = [i for i in valid_idx if output[i] is not None]
        if len(common_idx) < 10:
            out[method] = None
            continue
        method_t = np.array([output[i][1] for i in common_idx])
        method_proj, _ = pm.project_onto_line(method_t, axis, point)
        raw_proj_common = np.array([raw_proj[valid_idx.index(i)] for i in common_idx])
        lag, corr = pm.cross_correlation_lag(raw_proj_common, method_proj, max_lag=max_lag)
        out[method] = {"lag_samples": lag, "lag_s": lag * dt_median, "correlation": corr}
    return out


def plot_known_motion(results, output_dir):
    fig, ax = plt.subplots(figsize=(10, 6))
    for method in METHODS:
        t = translation_array(results[method])
        axis, point = pm.fit_line(translation_array(results["raw"]))
        proj, _ = pm.project_onto_line(t, axis, point)
        ax.plot(proj, label=method, alpha=0.8)
    ax.set_xlabel("frame index")
    ax.set_ylabel("position along dominant motion axis (m)")
    ax.set_title("known_motion clip: projected position by method")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "phase7_known_motion_comparison.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    report_lines = ["# Phase 7 smoothing comparison (2026-08-24)\n"]

    for name, session_dir in SESSIONS:
        print(f"Processing {name} ({session_dir})...")
        results, timestamps = run_all_methods(session_dir, FILTER_KWARGS_BY_SESSION[name])
        report_lines.append(f"\n## {name}\n")
        report_lines.append(f"session: `{session_dir}`, {len(results['raw'])} rows, "
                             f"{sum(m is not None for m in results['raw'])} non-null fused\n")

        if name == "static":
            metrics = static_metrics(results)
            report_lines.append("\n| method | trans std (mm) x/y/z | rot std (deg) |")
            report_lines.append("|---|---|---|")
            for method in METHODS:
                m = metrics[method]
                trans_str = "/".join(f"{v:.4f}" for v in m["trans_std_mm"])
                report_lines.append(f"| {method} | {trans_str} | {m['rot_std_deg']:.4f} |")

        elif name == "known_motion":
            metrics = known_motion_metrics(results)
            report_lines.append(f"\nknown leg distance: {KNOWN_LEG_DISTANCE_M * 1000:.0f}mm\n")
            report_lines.append("\n| method | leg distance errors (mm) | straightness "
                                 "median/max (mm) |")
            report_lines.append("|---|---|---|")
            for method in METHODS:
                m = metrics[method]
                legs_str = ", ".join(f"{e:.1f}" for e in m["leg_distance_errors_mm"])
                s = m["straightness_residual_mm"]
                report_lines.append(f"| {method} | {legs_str} | {s['median']:.2f}/{s['max']:.2f} |")
            plot_known_motion(results, OUTPUT_DIR)
            report_lines.append(f"\nPlot: `phase7_known_motion_comparison.png`\n")

        lags = lag_metrics(results, timestamps)
        report_lines.append("\n| method | lag (samples) | lag (s) | correlation |")
        report_lines.append("|---|---|---|---|")
        for method, lag_info in lags.items():
            if lag_info is None:
                report_lines.append(f"| {method} | n/a | n/a | n/a |")
            else:
                report_lines.append(f"| {method} | {lag_info['lag_samples']} | "
                                     f"{lag_info['lag_s']:.3f} | {lag_info['correlation']:.3f} |")

        report_path = os.path.join(OUTPUT_DIR, f"phase7_{name}_report.json")
        with open(report_path, "w") as f:
            json.dump({"static_or_known_motion_metrics":
                       metrics if name in ("static", "known_motion") else None,
                       "lag_metrics": lags}, f, indent=2)

    report_text = "\n".join(report_lines)
    report_out = os.path.join(OUTPUT_DIR, "phase7_smoothing_report.md")
    with open(report_out, "w") as f:
        f.write(report_text)
    print(report_text)
    print(f"\nWrote report to {report_out}")


if __name__ == "__main__":
    main()
