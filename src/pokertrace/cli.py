import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from .io import list_takes, read_take, validate_take, download_take

PIPELINE = Path(__file__).parent / '_pipeline'
TOOLS = {'refuse':'rig_tracking/refuse_session_poses.py',
         'prepare-template':'scene_mesh/complete_bottom.py',
         'track':'sparse_tracking/run_cotracker.py',
         'triangulate':'sparse_tracking/triangulate_and_validate.py',
         'select':'sparse_tracking/select_final_points.py',
         'package':'sparse_tracking/build_package.py',
         'export':'multimodal_sync/dataset_export.py',
         'record':'rig_tracking/rig_fusion_live.py',
         'calibrate':'camera_calibration/intrinsic_calibration.py'}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in TOOLS:
        command=argv[0];args=argv[1:]
        if command=='record' and '--help' not in args:
            for flag in ('--serials','--extrinsics','--calib-dir','--output','--geometry-config'):
                if flag not in args: raise SystemExit('Recording requires explicit '+flag+'; hardware acceptance is pending')
            if '--record' not in args:args=['--record']+args
        executable=os.environ.get('POKERTRACE_PROCESSING_PYTHON',sys.executable)
        raise SystemExit(subprocess.call([executable,str(PIPELINE/'scripts'/TOOLS[command])]+args))
    parser=argparse.ArgumentParser(description='PokeRTrace native dataset tools; CPU-only by default')
    sub=parser.add_subparsers(dest='command',required=True)
    for command in ['list','inspect','validate']:
        p=sub.add_parser(command);p.add_argument('root',type=Path)
        if command!='list':p.add_argument('take_id',nargs='?' if command=='validate' else None)
        if command=='validate':p.add_argument('--video',action='store_true');p.add_argument('--output',type=Path)
    p=sub.add_parser('download');p.add_argument('take_id');p.add_argument('--revision',required=True);p.add_argument('--repo',default='Ruihan28/PokeRTrace');p.add_argument('--output',type=Path)
    args=parser.parse_args(argv)
    if args.command=='list':result=[{'take_id':t['take_id'],'role':t['paper_role'],'frames':t['frames']} for t in list_takes(args.root)]
    elif args.command=='inspect':result=read_take(args.root,args.take_id,verify=False).metadata
    elif args.command=='download':result={'path':str(download_take(args.repo,args.revision,args.take_id,args.output).path)}
    else:
        ids=[args.take_id] if args.take_id else [t['take_id'] for t in list_takes(args.root)]
        result=[validate_take(args.root,tid,level='video' if args.video else 'structural') for tid in ids]
        if args.output:args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if args.command=='validate' and any(r['status']!='pass' for r in result):raise SystemExit(1)

if __name__=='__main__':main()
