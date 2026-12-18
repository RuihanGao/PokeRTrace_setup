"""Count the tactile / force / contact layers actually present in an exported HTML scene.

Known Issue 13: `playback_session.tactile_pose_for_row` branches on `field in row`, so a
`tactile_pose` key present with a NULL value returns None rather than deriving -- silently
removing the tactile point, the tactile trail AND the force arrows. The export still succeeds
and the file still opens at full size. **The only way to know the layers are populated is to
count them**, which is why this is a step and not an assumption.

Reads SCENE_DATA out of each HTML and reports, per file, how many timeline rows carry each
layer. Exits non-zero if any layer is empty.

Usage:
    ~/.sam2_venv/bin/python scripts/multimodal_sync/count_html_layers.py \
        --html take1=logs/<DATE>/<Obj>_tracking.html \
               take2=logs/<DATE>/<Obj>_take2_tracking.html \
        --output logs/<DATE>/<obj>_html_layer_counts.json
"""
import argparse
import json
import os
import re
import sys


def extract_scene_data(path):
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        text = fh.read()
    m = re.search(r'(?:const|var|window\.)\s*SCENE_DATA\s*=\s*', text)
    if not m:
        raise SystemExit(f'SCENE_DATA not found in {path}')
    start = text.index('{', m.end())
    depth, i, in_str, esc = 0, start, False, False
    while i < len(text):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
        i += 1
    raise SystemExit(f'unterminated SCENE_DATA in {path}')


def truthy_point(v):
    if v is None:
        return False
    if isinstance(v, (list, tuple)):
        return len(v) > 0 and all(x is not None for x in v)
    return bool(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--html', nargs='+', required=True,
                    help='LABEL=PATH pairs, or bare paths (basename becomes the label).')
    ap.add_argument('--output')
    args = ap.parse_args()

    files = []
    for spec in args.html:
        if '=' in spec:
            label, path = spec.split('=', 1)
        else:
            label, path = os.path.splitext(os.path.basename(spec))[0], spec
        files.append((label, path))

    out = {}
    for name, path in files:
        data = extract_scene_data(path)
        timeline = data.get('timeline') or data.get('frames') or []
        keys = sorted({k for row in timeline[:200] for k in row})
        n = len(timeline)
        counts = {
            'rows': n,
            # the exporter emits the pose as rig_position + rig_quaternion, not 'rig_pose'
            'rig_pose': sum(1 for r in timeline
                            if truthy_point(r.get('rig_position'))
                            and truthy_point(r.get('rig_quaternion'))),
            'tactile_point': sum(1 for r in timeline
                                 if truthy_point(r.get('tactile_point')
                                                 or r.get('tactile_pose'))),
            'force_vector': sum(1 for r in timeline
                                if truthy_point(r.get('force_vector') or r.get('force'))),
            'contact_flag': sum(1 for r in timeline if r.get('contact_flag')),
        }
        out[name] = {'file': os.path.basename(path), 'row_keys_seen': keys, **counts}
        print(f'=== {name}: {os.path.basename(path)}')
        print(f'    timeline rows   {counts["rows"]}')
        for layer in ('rig_pose', 'tactile_point', 'force_vector', 'contact_flag'):
            c = counts[layer]
            flag = 'POPULATED' if c > 0 else '*** EMPTY ***'
            print(f'    {layer:<15} {c:>6}  ({100*c/max(n,1):5.1f}%)  {flag}')
        print(f'    row keys: {keys}')
        print()

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        json.dump(out, open(args.output, 'w'), indent=2)
        print(f'wrote {args.output}')

    bad = [k for k, v in out.items()
           if min(v['tactile_point'], v['force_vector'], v['contact_flag']) == 0]
    if bad:
        print(f'EMPTY LAYER in: {bad}  -- see Known Issue 13; `tactile_pose` was probably '
              'nulled rather than deleted')
        return 1
    print(f'tactile_point, force_vector and contact_flag all populated in '
          f'{len(out)} file(s)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
