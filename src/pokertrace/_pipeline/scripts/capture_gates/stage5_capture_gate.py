"""Stage 5 gate: is the poke recording usable, and what contact threshold does it imply?

Run this straight after `refuse_session_poses.py --write`, before any tracking. It answers
four questions and prints the two flag values the export then needs.

1. **How many pokes, and where?** By sweeping an absolute force threshold and taking runs,
   not by the k-sigma rule. Known Issue 17: with `baseline_std` ~0.0045 N, 3 sigma sits inside
   this sensor's own drift and flagged 52 % of frames on the YellowToast take.

2. **What threshold?** The widest contiguous band of thresholds that yields the operator's
   reported poke count, reported with its boundary stability. Selecting on band width alone
   does NOT work and was tried: above every poke's hold level the count collapses to 1 and
   stays there over a wide range, so width rewards the wrong answer. The operator's count is
   the physically grounded input -- pass it with `--expect-pokes`.

3. **Is the baseline long enough, and the pose solved often enough?**

4. **Are the joint poses good?** Session-wide axis scatter mixes pose noise with the rig being
   genuinely repositioned between pokes; on the YellowToast take it read 8.10 deg against a
   ~8 deg gate while the poses were in fact fine. Measured WITHIN each hold -- where the rig
   is pressed down and actually still -- the same poses scored 2.25-3.19 deg. In-hold scatter
   is the number that reflects pose quality; both are printed.

Usage:
    ~/.sam2_venv/bin/python scripts/capture_gates/stage5_capture_gate.py \\
        --session scripts/rig_tracking/data/<OBJ>_poke_<DATE> \\
        --expect-pokes 3 \\
        --output logs/<DATE>/stage5_gate.json [--plot logs/<DATE>/force_trace.png]
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import _common as c

BASELINE_WINDOW_S = 45.0      # the window the exporter's --baseline-duration will use
MIN_BASELINE_S = 45.0         # PIPELINE's gate
MIN_POSE_FRACTION = 0.90      # PIPELINE's gate
IN_HOLD_SCATTER_LIMIT_DEG = 8.0
MIN_RUN_S = 0.8               # shorter than this is sensor twitch, not a poke


def resultant_magnitudes(rows, baseline_window_s):
    """(t, |resultant force|) with the per-taxel baseline offset removed.

    Matches `dataset_export.resultant_force_vector` + `subtract_baseline_offset`, so a
    threshold chosen here transfers to `--contact-threshold` unchanged.
    """
    t = np.array([r['t'] for r in rows], dtype=float)
    t -= t[0]
    forces = np.array([r['forces'] for r in rows], dtype=float)
    per_taxel_mean = forces[t <= baseline_window_s].mean(axis=0)
    return t, np.linalg.norm((forces - per_taxel_mean).sum(axis=1), axis=1)


def runs_above(flag, t, min_run_s):
    """[(start_idx, end_idx)] of maximal True runs lasting at least `min_run_s`."""
    out, i = [], 0
    while i < len(flag):
        if not flag[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(flag) and flag[j + 1]:
            j += 1
        if t[j] - t[i] >= min_run_s:
            out.append((i, j))
        i = j + 1
    return out


def contiguous_bands(sweep, thresholds):
    """[(run_count, lo_thr, hi_thr)] over a threshold sweep."""
    bands, i = [], 0
    while i < len(thresholds):
        j = i
        while (j + 1 < len(thresholds)
               and len(sweep[thresholds[j + 1]]) == len(sweep[thresholds[i]])):
            j += 1
        bands.append((len(sweep[thresholds[i]]), thresholds[i], thresholds[j]))
        i = j + 1
    return bands


def choose_threshold(bands, expect_pokes):
    """Widest contiguous band yielding `expect_pokes` runs -> (threshold, lo, hi).

    Selecting on width alone picks the band where only the strongest poke survives; see the
    module docstring. The operator's count is what makes the choice well posed.
    """
    matching = [b for b in bands if b[0] == expect_pokes]
    if not matching:
        return None, None, None
    _, lo, hi = max(matching, key=lambda b: b[2] - b[1])
    return round((lo + hi) / 2, 2), lo, hi


def pose_fraction_in_hold(rows, t, pokes, pose_field):
    """(n_hold_frames, n_solved, fraction) over the poke holds only.

    The scored window is the holds, not the session, because a session-wide rate mixes lost
    data with the force baseline -- where the rig is parked off the object, may legitimately
    be out of frame, and whose frames are trimmed before tracking anyway. See the call site
    for the CheeseBlock case that forced this and for the re-pin against shipped deliveries.

    Returns (0, 0, nan) when no poke window is available, so a caller that failed to find
    pokes gets an obviously-absent number rather than a spurious 100 %.
    """
    t = np.asarray(t, dtype=float)
    in_hold = np.zeros(len(rows), bool)
    for pk in pokes:
        in_hold |= (t >= pk['start_s']) & (t <= pk['end_s'])
    n = int(in_hold.sum())
    if n == 0:
        return 0, 0, float('nan')
    solved = sum(1 for r, m in zip(rows, in_hold) if m and r.get(pose_field))
    return n, solved, solved / n


def axis_scatter_deg(poses):
    """Angle of each pose's rig axis from their mean, in degrees."""
    axes = np.array([np.asarray(p['R'])[:, 2] / np.linalg.norm(np.asarray(p['R'])[:, 2])
                     for p in poses])
    mean = axes.mean(axis=0)
    mean /= np.linalg.norm(mean)
    return np.degrees(np.arccos(np.clip(axes @ mean, -1, 1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--session', required=True)
    ap.add_argument('--expect-pokes', type=int, required=True,
                    help='How many pokes the operator performed. The threshold sweep is '
                         'resolved against this; it is not inferred.')
    ap.add_argument('--pose-field', default='rig_pose_joint')
    ap.add_argument('--output', default=None)
    ap.add_argument('--plot', default=None)
    args = ap.parse_args()

    rows = c.load_rows(args.session)
    t, mag = resultant_magnitudes(rows, BASELINE_WINDOW_S)
    gate = c.Gate('Stage 5 -- poke capture')
    results = {'session': args.session, 'n_frames': len(rows),
               'duration_s': float(t[-1]), 'fps': float(len(rows) / t[-1])}

    base = mag[t <= BASELINE_WINDOW_S]
    results['baseline'] = {'mean_N': float(base.mean()), 'std_N': float(base.std())}
    gate.note('recording', f'{len(rows)} frames / {t[-1]:.1f} s at {len(rows)/t[-1]:.2f} Hz\n'
                           f'baseline mean {base.mean():.4f} N, std {base.std():.4f} N')

    # ---- threshold sweep ----
    thresholds = [round(x, 3) for x in np.arange(0.04, 0.46, 0.01)]
    sweep = {thr: runs_above(mag > thr, t, MIN_RUN_S) for thr in thresholds}
    bands = contiguous_bands(sweep, thresholds)
    results['bands'] = [{'runs': n, 'lo_N': lo, 'hi_N': hi} for n, lo, hi in bands]
    chosen, lo, hi = choose_threshold(bands, args.expect_pokes)

    k_sigma_fraction = float((mag > base.mean() + 3 * base.std()).mean())
    results['k_sigma_would_flag_fraction'] = k_sigma_fraction
    gate.note('the k-sigma default is unusable on this sensor (Known Issue 17)',
              f'3-sigma would flag {k_sigma_fraction*100:.1f}% of all frames')

    if chosen is None:
        counts = Counter(n for n, _, _ in bands)
        gate.check(False, f'a threshold band yields the reported {args.expect_pokes} pokes',
                   f'no threshold in 0.04-0.45 N gives {args.expect_pokes} runs.\n'
                   f'run counts seen: {dict(sorted(counts.items()))}\n'
                   'inspect the force trace before going further')
        results['chosen_threshold_N'] = None
        code = gate.report()
        if args.output:
            _write(args.output, gate, results)
        return code

    pokes = runs_above(mag > chosen, t, MIN_RUN_S)
    starts = np.array([[t[a] for a, _ in sweep[th]] for th in thresholds if lo <= th <= hi])
    ends = np.array([[t[b] for _, b in sweep[th]] for th in thresholds if lo <= th <= hi])
    results['chosen_threshold_N'] = chosen
    results['threshold_band_N'] = [lo, hi]
    gate.check(True, f'{args.expect_pokes} clean force runs',
               f'threshold band {lo:.2f}-{hi:.2f} N -> using {chosen:.2f} N\n'
               f'boundary stability across the band: start +/-{np.ptp(starts, axis=0).max():.2f} s, '
               f'end +/-{np.ptp(ends, axis=0).max():.2f} s')

    detail = []
    results['pokes'] = []
    for i, (a, b) in enumerate(pokes, 1):
        seg = mag[a:b + 1]
        detail.append(f'P{i}: {t[a]:6.1f} - {t[b]:6.1f} s  ({t[b]-t[a]:4.1f} s)  '
                      f'hold {np.median(seg):.3f} N  peak {seg.max():.3f} N')
        results['pokes'].append({'start_s': float(t[a]), 'end_s': float(t[b]),
                                 'hold_N': float(np.median(seg)),
                                 'peak_N': float(seg.max())})
    spike = int(mag.argmax())
    inside = any(a <= spike <= b for a, b in pokes)
    detail.append(f'global max {mag.max():.3f} N at {t[spike]:.1f} s -- '
                  f'{"inside a poke" if inside else "OUTSIDE every poke (a knock or a set-down)"}')
    gate.note('pokes', '\n'.join(detail))

    first_contact = t[pokes[0][0]]
    results['first_contact_s'] = float(first_contact)
    gate.check(first_contact >= MIN_BASELINE_S,
               f'at least {MIN_BASELINE_S:.0f} s of force baseline before the first poke',
               f'first contact at {first_contact:.1f} s')

    # ---- pose quality ----
    # Scored IN-HOLD, for the same reason the axis-scatter arm below is: a session-wide rate
    # mixes the poke holds (where a missing pose is lost data) with the 45-60 s force
    # baseline, where the rig is parked off the object, may legitimately be out of frame, and
    # whose frames `run_cotracker --trim-leading-still` discards anyway.
    #
    # CheeseBlock take 1 (2026-11-09) is the case that forced this: 78.6 % session-wide --
    # a FAIL -- while every frame of all five pokes solved. Its 305 missing poses were 94 %
    # in the pre-contact baseline (53.9 % solved there vs 100.0 % in the holds). Take 2,
    # same operator minutes later, read 98.4 % in the baseline and so passed session-wide on
    # what is the same quality of poke data.
    #
    # Re-pinned against every accepted delivery, and no verdict moves: all of c11 (92.3 %),
    # YellowToast v2 (94.0 %) and BrownSandwich (96.6 / 96.9 %) passed session-wide already,
    # and the in-hold rate is >= the session-wide rate on all of them.
    posed = [r for r in rows if r.get(args.pose_field)]
    frac = len(posed) / len(rows)
    results['pose_fraction'] = frac

    n_hold, n_hold_posed, hold_frac = pose_fraction_in_hold(
        rows, t, results['pokes'], args.pose_field)
    results['pose_fraction_in_hold'] = float(hold_frac)

    gate.check(hold_frac > MIN_POSE_FRACTION,
               f'rig pose solved on more than {MIN_POSE_FRACTION:.0%} of POKE-HOLD frames',
               f'in holds   {n_hold_posed}/{n_hold} ({hold_frac*100:.1f}%)  '
               '<- scored\n'
               f'session-wide {len(posed)}/{len(rows)} ({frac*100:.1f}%)  '
               '(includes the baseline, where the rig is parked off the object and the '
               'frames are trimmed before tracking)\n'
               f'field `{args.pose_field}`')

    idx = [i for i, r in enumerate(rows) if r.get(args.pose_field)]
    all_scatter = axis_scatter_deg([rows[i][args.pose_field] for i in idx])
    tt = t[idx]
    lines = [f'session-wide p90 {np.percentile(all_scatter, 90):5.2f} deg  '
             '(mixes pose noise with the rig being repositioned between pokes)']
    worst_hold = 0.0
    results['in_hold_scatter_p90_deg'] = []
    for i, pk in enumerate(results['pokes'], 1):
        m = (tt >= pk['start_s']) & (tt <= pk['end_s'])
        if m.sum() < 5:
            continue
        hold = axis_scatter_deg([rows[j][args.pose_field] for j, keep in zip(idx, m) if keep])
        p90 = float(np.percentile(hold, 90))
        worst_hold = max(worst_hold, p90)
        results['in_hold_scatter_p90_deg'].append(p90)
        lines.append(f'hold P{i} p90 {p90:5.2f} deg  (n={int(m.sum())})')
    gate.check(worst_hold < IN_HOLD_SCATTER_LIMIT_DEG,
               f'in-hold joint axis scatter p90 below {IN_HOLD_SCATTER_LIMIT_DEG:.0f} deg',
               '\n'.join(lines) + '\nthe in-hold figure is the one that reflects pose quality')

    gate.note('next step', f'dataset_export.py --contact-threshold {chosen:.2f} '
                           '--contact-max-distance 0.04 --baseline-duration 45.0')

    if args.plot:
        _plot(args.plot, t, mag, chosen, pokes)
        print(f'  wrote {args.plot}')
    code = gate.report()
    if args.output:
        _write(args.output, gate, results)
    return code


def _write(path, gate, results):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as fh:
        json.dump({'passed': not gate.failed, 'results': results}, fh, indent=2)
    print(f'  wrote {path}')


def _plot(path, t, mag, threshold, pokes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.plot(t, mag, lw=0.8, color='#333')
    ax.axhline(threshold, color='crimson', ls='--', lw=1.2,
               label=f'chosen threshold {threshold:.2f} N')
    ax.axvspan(0, BASELINE_WINDOW_S, color='#88bb88', alpha=0.18,
               label=f'baseline {BASELINE_WINDOW_S:.0f} s')
    for i, (a, b) in enumerate(pokes, 1):
        ax.axvspan(t[a], t[b], color='#d62728', alpha=0.18)
        ax.text((t[a] + t[b]) / 2, mag.max() * 0.95, f'P{i}', ha='center', fontsize=9)
    ax.set_xlabel('time [s]')
    ax.set_ylabel('|resultant force| [N]')
    ax.set_title('baseline-subtracted resultant force')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=130)


if __name__ == '__main__':
    raise SystemExit(main())
