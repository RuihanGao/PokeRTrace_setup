"""Grade a `multi_cam_rig_pose.py` recording BEFORE fitting extrinsics from it.

`compute_extrinsics.py` reports how many samples survived filtering, but not the two things
that actually decide whether a recording session was any good:

1. **Joint-solve fraction.** A single planar AprilTag's pose has a 2-solution IPPE ambiguity
   that, at this rig's viewing distances, is tied to within a fraction of a pixel of
   reprojection error -- no single-frame signal can pick the right one. `best_rig_estimate_joint`
   only escapes it when a camera sees **>=2 of the rig's 3 tags at once**, which it signals by
   recording `tag_id_*: null`. Historically *every* round before 2026-08-28 was 100% ambiguous;
   with the joint solve firing, the jointly-solved subset measured exactly 0.00%.

   Two different fractions get quoted for this and they must not be confused. **Per-camera**
   is the fraction of samples in which *that one* camera solved jointly -- the figure the
   2026-08-28 plan records as 41-60%. **Both-joint** is the fraction where *neither* camera
   fell back, which is what survives `--drop-ambiguous`, and is necessarily lower: the same
   recording measures 27-36%. This tool reports both and **gates on both-joint**, since that
   is the subset a clean fit can actually use. Verified against the real historical files: round10
   (2026-08-24) reproduces 0% joint / 100% ambiguous, and the 2026-08-28 post-fix subset
   reproduces 0.0% ambiguity among jointly-solved samples.
2. **Ambiguity rate**, split by whether the joint solve fired. This separates "the fix is
   working" from "the fix never got a chance because the rig was waved with one tag facing
   each camera".

Both are properties of how the rig was physically waved, so they need to be checked while the
hardware is still set up and a re-record is cheap -- not after a bad fit has propagated into a
session's frozen `camera_meta.json`.

Usage:
    python3 scripts/rig_tracking/analyze_extrinsic_samples.py \
        --input scripts/rig_tracking/data/pairwise_extrinsic_samples_uiuc_20261005.jsonl
"""
import argparse
import collections
import json

# Gate on the both-cameras-joint fraction. The best previous session (2026-08-28, with the
# joint solve active) reached 27-36%, so 35% asks for a recording at least as good as the
# best one ever taken here -- demanding but demonstrably achievable. Raise it if a wave
# clears it easily; the more unambiguous samples the fit gets, the better.
MIN_JOINT_FRACTION = 0.35
MIN_SAMPLES_PER_PAIR = 500


def summarize_pair(entries):
    """Per-pair stats. `both_joint` means neither camera fell back to a single-tag solve."""
    total = len(entries)
    both_joint = [e for e in entries
                  if e.get('tag_id_a') is None and e.get('tag_id_b') is None]
    any_fallback = [e for e in entries
                    if e.get('tag_id_a') is not None or e.get('tag_id_b') is not None]

    def ambiguous_fraction(rows):
        if not rows:
            return None
        n = sum(1 for e in rows
                if e.get('ambiguous_a') or e.get('ambiguous_b'))
        return n / float(len(rows))

    reproj = [max(e.get('reproj_err_px_a', 0.0), e.get('reproj_err_px_b', 0.0))
              for e in entries]
    reproj.sort()
    # Per-camera fractions, reported separately so this tool's numbers can be compared
    # against the 41-60% figures quoted in the 2026-08-28 plan without confusion.
    joint_a = sum(1 for e in entries if e.get('tag_id_a') is None)
    joint_b = sum(1 for e in entries if e.get('tag_id_b') is None)
    return {
        'total': total,
        'n_both_joint': len(both_joint),
        'joint_fraction': (len(both_joint) / float(total)) if total else 0.0,
        'joint_fraction_cam_a': (joint_a / float(total)) if total else 0.0,
        'joint_fraction_cam_b': (joint_b / float(total)) if total else 0.0,
        'ambiguous_fraction_joint': ambiguous_fraction(both_joint),
        'ambiguous_fraction_fallback': ambiguous_fraction(any_fallback),
        'median_reproj_px': reproj[len(reproj) // 2] if reproj else None,
    }


def grade_pair(stats, min_joint_fraction=MIN_JOINT_FRACTION,
               min_samples=MIN_SAMPLES_PER_PAIR):
    """Verdict + reasons for one camera pair. Pure logic, unit-tested."""
    reasons = []
    if stats['total'] < min_samples:
        reasons.append(f'only {stats["total"]} samples, want >={min_samples} '
                       '(wave longer / keep both cameras seeing the rig)')
    if stats['joint_fraction'] < min_joint_fraction:
        reasons.append(
            f'joint multi-tag solve fired on only {100 * stats["joint_fraction"]:.0f}% of '
            f'samples, want >={100 * min_joint_fraction:.0f}% -- keep >=2 of the rig\'s 3 '
            'tags visible to each camera')
    amb = stats['ambiguous_fraction_joint']
    if amb is not None and amb > 0.05:
        reasons.append(f'{100 * amb:.1f}% of jointly-solved samples are still flagged '
                       'ambiguous, which should not happen -- investigate before fitting')
    if stats['n_both_joint'] < min_samples // 2:
        reasons.append(f'only {stats["n_both_joint"]} unambiguous samples would survive '
                       '--drop-ambiguous')
    return {'ok': not reasons, 'reasons': reasons}


def load_by_pair(path):
    by_pair = collections.defaultdict(list)
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            by_pair[(entry['cam_a'], entry['cam_b'])].append(entry)
    return by_pair


def parse_args():
    parser = argparse.ArgumentParser(
        description='Grade a pairwise extrinsic-sample recording before fitting from it.')
    parser.add_argument('--input', required=True, type=str)
    parser.add_argument('--min-joint-fraction', default=MIN_JOINT_FRACTION, type=float)
    parser.add_argument('--min-samples', default=MIN_SAMPLES_PER_PAIR, type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    by_pair = load_by_pair(args.input)
    if not by_pair:
        print(f'No samples in {args.input}')
        return 1

    print(f'\n{"pair":<20}{"samples":<10}{"joint% both":<13}{"joint% per-cam":<17}'
          f'{"amb(joint)":<13}{"amb(fallb)":<13}{"med px":<9}verdict')
    print('-' * 104)
    all_ok = True
    for (a, b), entries in sorted(by_pair.items()):
        s = summarize_pair(entries)
        g = grade_pair(s, args.min_joint_fraction, args.min_samples)
        all_ok &= g['ok']
        fmt = lambda v: '--' if v is None else f'{100 * v:.1f}%'
        per_cam = (f'{100 * s["joint_fraction_cam_a"]:.0f}%/'
                   f'{100 * s["joint_fraction_cam_b"]:.0f}%')
        print(f'{a[-6:] + "->" + b[-6:]:<20}{s["total"]:<10}'
              f'{100 * s["joint_fraction"]:<13.0f}{per_cam:<17}'
              f'{fmt(s["ambiguous_fraction_joint"]):<13}'
              f'{fmt(s["ambiguous_fraction_fallback"]):<13}'
              f'{s["median_reproj_px"]:<9.2f}{"PASS" if g["ok"] else "FAIL"}')
        for reason in g['reasons']:
            print(f'{"":<32}  - {reason}')
    print('-' * 104)
    print('Recording looks good -- proceed to compute_extrinsics.py --drop-ambiguous'
          if all_ok else 'Recording is weak -- prefer re-waving the rig over fitting from this')
    return 0 if all_ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
