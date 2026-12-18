"""Count the tactile / force / contact layers actually present in an exported HTML scene.

Known Issue 13: `playback_session.tactile_pose_for_row` branches on `field in row`, so a
`tactile_pose` key present with a NULL value returns None rather than deriving -- silently
removing the tactile point, the tactile trail AND the force arrows. The export still
succeeds, the file still opens, and the viewer simply shows nothing where the tactile data
should be. The only way to know the layers are populated is to count them.

Promoted into capture_gates on 2026-11-20 after being hand-written twice (BrownSandwich
2026-11-09, BrownBird_Sitting 2026-11-20). Exits non-zero if any take has an empty layer.

    ~/.sam2_venv/bin/python scripts/capture_gates/stage7_html_layers.py \\
        --html take1=logs/<DATE>/<OBJ>_tracking.html \\
        --html take2=logs/<DATE>/<OBJ>_take2_tracking.html \\
        --output logs/<DATE>/<obj>_html_layer_counts.json
"""
import argparse
import json
import os
import re

LAYERS = ('rig_pose', 'tactile_point', 'force_vector', 'contact_flag')


def extract_scene_data(text):
    """The SCENE_DATA object literal out of an exported HTML page.

    Counts braces rather than regex-matching the whole object, and tracks string literals
    and escapes -- a label containing '}' would otherwise truncate the parse.
    """
    m = re.search(r'(?:const|var|let|window\.)\s*SCENE_DATA\s*=\s*', text)
    if not m:
        raise ValueError('SCENE_DATA not found')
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
    raise ValueError('unterminated SCENE_DATA')


def truthy_point(v):
    """Is this a real coordinate? [0,0,0] is a legitimate position and must count."""
    if v is None:
        return False
    if isinstance(v, (list, tuple)):
        return len(v) > 0 and all(x is not None for x in v)
    return bool(v)


def count_layers(timeline):
    """Per-layer populated-row counts. The exporter emits the pose as rig_position +
    rig_quaternion rather than a single 'rig_pose' field, and both are required."""
    return {
        'rows': len(timeline),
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


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--html', action='append', required=True,
                    help='name=path/to/scene.html (repeatable).')
    ap.add_argument('--output')
    return ap.parse_args()


def main():
    args = parse_args()
    out, empty = {}, []
    print('=== Stage 7 -- exported HTML layers ===')
    for spec in args.html:
        name, _, path = spec.partition('=')
        with open(path, 'r', encoding='utf-8', errors='replace') as fh:
            data = extract_scene_data(fh.read())
        timeline = data.get('timeline') or data.get('frames') or []
        counts = count_layers(timeline)
        out[name] = {'file': os.path.basename(path), **counts}
        print(f'  {name}: {os.path.basename(path)}  ({counts["rows"]} timeline rows)')
        for layer in LAYERS:
            c, n = counts[layer], max(counts['rows'], 1)
            verdict = 'POPULATED' if c > 0 else '*** EMPTY ***'
            print(f'      {layer:<15}{c:>6}  ({100 * c / n:5.1f}%)  {verdict}')
        if min(counts[l] for l in ('tactile_point', 'force_vector', 'contact_flag')) == 0:
            empty.append(name)
    if args.output:
        with open(args.output, 'w') as fh:
            json.dump(out, fh, indent=2)
        print(f'  wrote {args.output}')
    if empty:
        print(f'  -> Stage 7 -- exported HTML layers: FAILED (empty layer in {empty}); '
              'if tactile is 0 you nulled tactile_pose instead of deleting it')
        return 1
    print('  -> Stage 7 -- exported HTML layers: passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
