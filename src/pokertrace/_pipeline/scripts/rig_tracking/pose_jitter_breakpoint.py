"""Phase 6 breakpoint (plan `2026-08-19_deformation_capture_pose_refinement_cad.md`): run
pose_metrics.py against the 3 diagnostic clips (static / known-motion / real-poke) and write a
results table + plots to logs/20260824/, ending in the one-sentence noise-floor conclusion Phase 7
must beat.

Manual diagnostic/report tool, not unit-tested itself -- same precedent as
quantify_pose_oscillation.py / bandwidth_check.py: no new reshape/parsing logic beyond
pose_metrics.py's already-tested pure functions, just orchestration + matplotlib/text output.

Run from the repo root (paths below are relative to it, matching where the clips were actually
recorded from):
    python3 scripts/rig_tracking/pose_jitter_breakpoint.py
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import extrinsics_fit as ef
import pose_metrics as pm
import tag_ambiguity_diagnostic as tad

SESSIONS = [
    ("static", "data/phase6_static_20260824"),
    ("known_motion", "data/phase6_known_motion_20260824"),
    ("poke", "scripts/rig_tracking/data/c9_poke_session_20260821_v2"),
]
KNOWN_LEG_DISTANCE_M = 0.15  # 15cm ruler, per the user's known-motion clip
JUMP_THRESHOLD_DEG = 90.0  # same convention as quantify_pose_oscillation.py's rot_outliers
OUTPUT_DIR = "logs/20260824"


def analyze_session(name, manifest_path):
    rows = pm.load_manifest_rows(manifest_path)
    translations, rotations, indices = pm.rig_pose_arrays(rows)
    ts = np.array([row["t"] for row in rows if row["rig_pose"] is not None])

    trans_deltas, rot_deltas, num_gaps = pm.frame_to_frame_deltas(translations, rotations, indices)
    jump_rate_val, num_flips = pm.jump_rate(rot_deltas, threshold_deg=JUMP_THRESHOLD_DEG)

    # Static is stationary by construction -- a window spanning the whole clip degenerates to a
    # plain global mean. The other two clips have real motion, so a much shorter window (~3s at
    # this session's own median sample rate) is needed to leave mostly noise in the residual.
    dt_median = float(np.median(np.diff(ts))) if len(ts) > 1 else 0.1
    window = len(translations) if name == "static" else max(1, int(round(3.0 / dt_median)))

    trans_std = pm.translation_std_about_local_mean(translations, window=window)
    rot_std_deg = pm.rotation_deviation_std_deg(rotations, window=window)
    trans_spread, rot_spread_deg = pm.inter_camera_disagreement(rows)
    reproj = pm.reprojection_error_distribution(rows)
    freqs, power = pm.translation_power_spectrum(translations, dt_median)

    result = {
        "name": name,
        "manifest_path": manifest_path,
        "n_rows": len(rows),
        "n_pose_rows": len(translations),
        "dropout_rate": pm.dropout_rate(rows),
        "dt_median_s": dt_median,
        "trans_std_mm": trans_std * 1000.0,
        "rot_std_deg": rot_std_deg,
        "trans_delta_mean_mm": float(trans_deltas.mean()) * 1000.0 if len(trans_deltas) else float("nan"),
        "trans_delta_max_mm": float(trans_deltas.max()) * 1000.0 if len(trans_deltas) else float("nan"),
        "rot_delta_mean_deg": float(rot_deltas.mean()) if len(rot_deltas) else float("nan"),
        "rot_delta_max_deg": float(rot_deltas.max()) if len(rot_deltas) else float("nan"),
        "num_gaps": num_gaps,
        "jump_rate": jump_rate_val,
        "num_flips": num_flips,
        "n_multi_cam_rows": len(trans_spread),
        "inter_cam_trans_median_mm": float(np.median(trans_spread)) * 1000.0 if len(trans_spread) else float("nan"),
        "inter_cam_rot_median_deg": float(np.median(rot_spread_deg)) if len(rot_spread_deg) else float("nan"),
        "reproj_median_px": {serial: float(np.median(v)) for serial, v in reproj.items() if len(v)},
        "translations": translations,
        "rotations": rotations,
        "ts": ts,
        "freqs": freqs,
        "power": power,
    }
    return result


def analyze_known_motion(result, translations):
    axis, point = pm.fit_line(translations)
    proj, residual = pm.project_onto_line(translations, axis, point)
    turning_idx = pm.zigzag_turning_points(proj, min_amplitude=0.05)
    leg_distances = np.abs(np.diff(proj[turning_idx]))
    result.update({
        "axis": axis,
        "proj": proj,
        "residual_mm": residual * 1000.0,
        "turning_idx": turning_idx,
        "leg_distances_m": leg_distances,
        "leg_distance_errors_mm": (leg_distances - KNOWN_LEG_DISTANCE_M) * 1000.0,
    })
    return result


def plot_static(result, out_dir):
    translations = result["translations"]
    ts = result["ts"] - result["ts"][0]
    centered_mm = (translations - translations.mean(axis=0)) * 1000.0

    fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
    for i, label in enumerate(["x", "y", "z"]):
        axes[i].plot(ts, centered_mm[:, i], linewidth=0.8)
        axes[i].set_ylabel(f"{label} (mm)")
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Static clip: translation about its own mean")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "phase6_static_translation.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    for i, label in enumerate(["x", "y", "z"]):
        ax.plot(result["freqs"], result["power"][:, i], label=label, linewidth=0.8)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power")
    ax.set_yscale("log")
    ax.legend()
    ax.set_title("Static clip: translation power spectrum")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "phase6_static_power_spectrum.png"), dpi=150)
    plt.close(fig)


def plot_known_motion(result, out_dir):
    ts = result["ts"] - result["ts"][0]
    proj_cm = result["proj"] * 100.0
    turning_idx = result["turning_idx"]

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(ts, proj_cm, linewidth=0.8)
    axes[0].plot(ts[turning_idx], proj_cm[turning_idx], "ro", label="detected turning point")
    axes[0].set_ylabel("position along slide axis (cm)")
    axes[0].legend()
    axes[1].plot(ts, result["residual_mm"], linewidth=0.8, color="tab:orange")
    axes[1].set_ylabel("perpendicular residual (mm)")
    axes[1].set_xlabel("time (s)")
    fig.suptitle("Known-motion clip: projected position + straightness residual")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "phase6_known_motion.png"), dpi=150)
    plt.close(fig)


def format_report(results, known_motion_extra, ambiguity_results):
    lines = []
    lines.append("# Phase 6 -- pose jitter/noise quantification (2026-08-24)\n")
    lines.append("## Per-session summary\n")
    header = ("| session | rows | dropout | trans std (mm, x/y/z) | rot std (deg) | "
              "f2f trans mean/max (mm) | f2f rot mean/max (deg) | flips | inter-cam trans/rot "
              "median (mm/deg, n) | reproj median px |")
    sep = "|---" * 9 + "|"
    lines.append(header)
    lines.append(sep)
    for r in results:
        trans_std_str = "/".join(f"{v:.2f}" for v in r["trans_std_mm"])
        reproj_str = ", ".join(f"{k}:{v:.2f}" for k, v in r["reproj_median_px"].items())
        lines.append(
            f"| {r['name']} | {r['n_pose_rows']}/{r['n_rows']} | {r['dropout_rate']:.3f} | "
            f"{trans_std_str} | {r['rot_std_deg']:.3f} | "
            f"{r['trans_delta_mean_mm']:.2f}/{r['trans_delta_max_mm']:.2f} | "
            f"{r['rot_delta_mean_deg']:.2f}/{r['rot_delta_max_deg']:.2f} | "
            f"{r['num_flips']} ({r['jump_rate']*100:.1f}%) | "
            f"{r['inter_cam_trans_median_mm']:.2f}/{r['inter_cam_rot_median_deg']:.2f} "
            f"(n={r['n_multi_cam_rows']}) | {reproj_str} |"
        )
    lines.append("")

    lines.append("## Known-motion distance/straightness check (ground truth = "
                  f"{KNOWN_LEG_DISTANCE_M*100:.0f} cm ruler, slid back and forth)\n")
    leg_m = known_motion_extra["leg_distances_m"]
    err_mm = known_motion_extra["leg_distance_errors_mm"]
    lines.append(f"- Legs detected: {len(leg_m)} (from {len(known_motion_extra['turning_idx'])} "
                 "turning points)")
    lines.append("- Leg distances (cm): " + ", ".join(f"{v*100:.2f}" for v in leg_m))
    lines.append(f"- Leg distance error vs {KNOWN_LEG_DISTANCE_M*100:.0f}cm ground truth: "
                 f"median {np.median(err_mm):.2f} mm, mean {np.mean(err_mm):.2f} mm, "
                 f"max abs {np.max(np.abs(err_mm)):.2f} mm")
    resid = known_motion_extra["residual_mm"]
    lines.append(f"- Straightness residual (perpendicular to fitted slide axis): "
                 f"median {np.median(resid):.2f} mm, mean {np.mean(resid):.2f} mm, "
                 f"max {np.max(resid):.2f} mm")
    lines.append("")

    lines.append("## Root-cause finding: PnP planar-flip ambiguity, not continuous noise\n")
    lines.append(
        "`solve_planar_pnp` already flags each tag solve as `ambiguous` when a second "
        "IPPE_SQUARE candidate is within 1px of the best one's reprojection error (added "
        "2026-08-05 for a different symptom). Re-solving every raw per-tag corner detection "
        "already logged in each manifest (Phase 2's `detections`) against that same flag, and "
        "comparing same-camera same-instant tag-pair rig-pose disagreement (all 3 rig tags are "
        "rigid on one physical rig, so two tags seen by one camera at the same instant should "
        "agree to within detection noise if the pose solve and geometry model are both correct):\n"
    )
    lines.append("| session | ambiguous fraction | same-camera tag-pair disagreement (deg) |")
    lines.append("|---|---|---|")
    for r in ambiguity_results:
        d = r["disagreements_deg"]
        disagreement_str = (f"median={np.median(d):.1f}, mean={d.mean():.1f}, n={len(d)}"
                            if len(d) else "n/a")
        lines.append(f"| {os.path.basename(r['session_dir'])} | "
                     f"{r['n_ambiguous']}/{r['n_tags_total']} "
                     f"({100*r['ambiguous_fraction']:.1f}%) | {disagreement_str} |")
    lines.append("")
    lines.append(
        "**Essentially every rig-tag PnP solve in all 3 clips is flagged ambiguous "
        "(99.7-100%), and same-camera tag-pairs that should agree disagree by ~84-152 degrees "
        "median/mean.** This is not sensor noise on a well-constrained pose -- it's the "
        "documented 2-solution planar ambiguity, present essentially always for these tags at "
        "this viewing distance/tilt, with no disambiguation beyond a per-tag, per-frame "
        "coin-flip (`solve_planar_pnp` picks whichever of 2 near-tied candidates has "
        "marginally lower reprojection error, which is not a meaningful tiebreak when both "
        "are genuinely close). This is almost certainly the dominant driver of the large "
        "frame-to-frame deltas and inter-camera disagreement numbers in the table above, and "
        "likely affects every rig-tracking session recorded to date, not just these 3 clips.\n"
    )

    lines.append("## Conclusion\n")
    static = next(r for r in results if r["name"] == "static")
    trans_std_mm = static["trans_std_mm"]
    worst_axis_mm = float(np.max(trans_std_mm))
    lines.append(
        f"**The static clip's residual-about-local-mean numbers ({worst_axis_mm:.2f} mm worst-axis "
        f"translation, {static['rot_std_deg']:.3f} deg rotation) are NOT a trustworthy continuous "
        "noise floor -- they're contaminated by a near-100%-prevalence PnP planar-flip ambiguity "
        "in the rig's own 3 tags (see root-cause section above), which produces large discrete-ish "
        "jumps in the underlying per-tag/per-camera estimates that partially wash out in the "
        "EMA-fused `rig_pose` this table measures. A real noise-floor number isn't meaningful "
        "until this ambiguity is resolved (e.g. multi-tag/multi-camera joint disambiguation, or "
        "picking the candidate closest to a temporally-consistent prior) -- that is a prerequisite "
        "for Phase 7, not something Phase 7's smoothing can paper over on its own.**"
    )
    return "\n".join(lines)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results = []
    for name, path in SESSIONS:
        manifest_path = os.path.join(path, "manifest.jsonl")
        print(f"Analyzing {name} ({manifest_path})...")
        results.append(analyze_session(name, manifest_path))

    static_result = next(r for r in results if r["name"] == "static")
    known_motion_result = next(r for r in results if r["name"] == "known_motion")
    known_motion_result = analyze_known_motion(known_motion_result, known_motion_result["translations"])

    plot_static(static_result, OUTPUT_DIR)
    plot_known_motion(known_motion_result, OUTPUT_DIR)

    ambiguity_results = []
    for name, path in SESSIONS:
        print(f"Ambiguity diagnostic for {name} ({path})...")
        ambiguity_results.append(tad.analyze_session(path))

    report = format_report(results, known_motion_result, ambiguity_results)
    report_path = os.path.join(OUTPUT_DIR, "phase6_pose_jitter_report.md")
    with open(report_path, "w") as f:
        f.write(report)

    print(report)
    print(f"\nWrote report to {report_path} and plots to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
