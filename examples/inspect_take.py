"""python examples/inspect_take.py DATASET_ROOT BrownSandwich/take1"""
import sys
import numpy as np
from pokertrace import read_take
capture=read_take(sys.argv[1],sys.argv[2])
xyz,valid=capture.valid_xyz()
print(capture.metadata['take_id'],capture.metadata['paper_role'])
print('Frames:',capture.metadata['frames'],'finite 3D fraction:',float(valid.mean()))
force=capture.force
print('Mean finite force norm (N):',float(np.nanmean(np.sqrt(force['fx']**2+force['fy']**2+force['fz']**2))))
