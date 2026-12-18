"""Build the `<session>_export` directory that `scene_export_threejs.py` consumes.

Three things have to be true of the result, and two of them have bitten this project:

1. `rig_pose` must carry the JOINT pose. The live recorder stores single-tag poses, which
   are the ~100%-ambiguous planar case (Known Issue 14); `refuse_session_poses.py --write`
   adds `rig_pose_joint`, and the exporter reads `rig_pose`.

2. `tactile_pose` must be **deleted, never set to None** (Known Issue 13).
   `playback_session.tactile_pose_for_row` branches on `field in row`, so a key that is
   present-but-null returns None rather than deriving the pose -- which silently removes the
   tactile point, the tactile trail AND the force arrows from the visualisation. This script
   refuses to write a null `tactile_pose` and asserts the key is absent afterwards.

3. `frames/` is symlinked, not copied -- these sessions are gigabytes of PNGs.

    python3 scripts/multimodal_sync/make_export_session.py \
        --session scripts/rig_tracking/data/<name> \
        --output  scripts/rig_tracking/data/<name>_export
"""
import argparse
import json
import os
import shutil


def export_row(row, pose_field='rig_pose_joint'):
    """One manifest row rewritten for export. Pure, so the Known Issue 13 contract is
    unit-testable without a session on disk."""
    out = dict(row)
    out['rig_pose'] = row.get(pose_field)
    out.pop('tactile_pose', None)       # DELETE -- never `out['tactile_pose'] = None`
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--session', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--pose-field', default='rig_pose_joint')
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    shutil.copy(os.path.join(args.session, 'camera_meta.json'),
                os.path.join(args.output, 'camera_meta.json'))

    link = os.path.join(args.output, 'frames')
    if os.path.islink(link) or os.path.exists(link):
        os.remove(link) if os.path.islink(link) else None
    if not os.path.exists(link):
        os.symlink(os.path.abspath(os.path.join(args.session, 'frames')), link)

    src = os.path.join(args.session, 'manifest.jsonl')
    dst = os.path.join(args.output, 'manifest.jsonl')
    n = n_pose = 0
    with open(src) as fh_in, open(dst, 'w') as fh_out:
        for line in fh_in:
            if not line.strip():
                continue
            row = export_row(json.loads(line), args.pose_field)
            assert 'tactile_pose' not in row, 'tactile_pose must be absent, not null'
            n += 1
            n_pose += row.get('rig_pose') is not None
            fh_out.write(json.dumps(row) + '\n')

    print(f'Wrote {dst}: {n} rows, rig_pose set on {n_pose} ({100*n_pose/n:.1f}%) '
          f'from {args.pose_field}')
    print(f'frames -> {os.readlink(link)}')


if __name__ == '__main__':
    main()
