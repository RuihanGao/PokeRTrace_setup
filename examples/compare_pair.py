"""python examples/compare_pair.py ROOT BrownSandwich/take1 BrownSandwich/take2"""
import sys
from pokertrace import read_take
from pokertrace.io.geometry import paired_selected_ids
first,second=(read_take(sys.argv[1],s) for s in sys.argv[2:4])
ids,first_rows,second_rows=paired_selected_ids(first,second)
print('Shared candidate identity verified. Shared selected IDs:',len(ids))
for point_id,a,b in zip(ids,first_rows,second_rows): print(int(point_id),int(a),int(b))
