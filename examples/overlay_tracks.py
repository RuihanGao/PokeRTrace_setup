"""python examples/overlay_tracks.py ROOT TAKE_ID CAMERA_SERIAL OUTPUT.png [FRAME]"""
import sys
import cv2
import numpy as np
from pokertrace import read_take
from pokertrace.io.geometry import project_world
capture=read_take(sys.argv[1],sys.argv[2]);serial=sys.argv[3]
frame=int(sys.argv[5]) if len(sys.argv)>5 else capture.metadata['tracking_start_frame']
if not 0<=frame<capture.metadata['frames']:raise ValueError('Frame outside capture')
cap=cv2.VideoCapture(str(capture.path/'videos'/(serial+'.mp4')));cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,image=cap.read();cap.release()
if not ok:raise ValueError('Video frame unavailable')
with capture.open_tracking() as h:
    serials=[v.decode() if isinstance(v,bytes) else str(v) for v in h['camera_serials'][()]]
    c=serials.index(serial);uv=h['uv'][:,frame,c,:];visible=h['visibility'][:,frame,c]
    projected,valid=project_world(capture.cameras[serial],h['xyz_triangulated'][:,frame,:])
for p,v,q,g in zip(uv,visible,projected,valid):
    if np.isfinite(p).all():cv2.circle(image,tuple(np.rint(p).astype(int)),3,(0,255,0),-1 if v else 1)
    if g:cv2.drawMarker(image,tuple(np.rint(q).astype(int)),(255,0,255),cv2.MARKER_CROSS,5,1)
if not cv2.imwrite(sys.argv[4],image):raise IOError('Could not write overlay')
