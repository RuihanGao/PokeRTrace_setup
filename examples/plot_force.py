"""python examples/plot_force.py DATASET_ROOT TAKE_ID output.png (visualization extra)."""
import sys
import numpy as np
import matplotlib.pyplot as plt
from pokertrace import read_take
capture=read_take(sys.argv[1],sys.argv[2]);f=capture.force
t=f['timestamp']-f['timestamp'][0]
for axis in ['fx','fy','fz']:plt.plot(t,f[axis],label=axis)
plt.xlabel('Recorder time (s)');plt.ylabel('Force on object, world frame (N)');plt.legend();plt.tight_layout();plt.savefig(sys.argv[3],dpi=160)
