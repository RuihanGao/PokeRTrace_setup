import json
import subprocess
import sys
from pathlib import Path
import h5py
import numpy as np
import pytest
from pokertrace.io.native import safe_path, checksum, read_numeric_csv
from pokertrace import list_takes, download_take

@pytest.mark.parametrize('name',['../secret','/etc/passwd','a/../../secret','a\\b'])
def test_reject_unsafe_paths(tmp_path,name):
    with pytest.raises(ValueError): safe_path(tmp_path,name)

def test_symlink_escape(tmp_path):
    (tmp_path/'escape').symlink_to(tmp_path.parent)
    with pytest.raises(ValueError): safe_path(tmp_path,'escape/anything')

def test_csv_missing_zero_and_flags(tmp_path):
    p=tmp_path/'force.csv';p.write_text('frame,timestamp,fx,contact_flag\n0,100,0,false\n1,100.1,,true\n')
    data=read_numeric_csv(p)
    assert data['fx'][0]==0 and np.isnan(data['fx'][1])
    assert data['contact_flag'].tolist()==[0,1]

def test_default_catalog_excludes_superseded():
    m={'takes':[{'take_id':'a/take1','release_status':'paper'},{'take_id':'a/take0','release_status':'superseded'}]}
    assert len(list_takes(m))==1 and len(list_takes(m,include_nonfinal=True))==2

def test_download_requires_immutable_revision():
    with pytest.raises(ValueError,match='immutable'):download_take('unused','main','A/take1')

def test_import_does_not_load_hardware_or_gpu():
    code='import sys,pokertrace; assert not any(x in sys.modules for x in ["torch","rospy","pyrealsense2","open3d","cv2"])'
    subprocess.run([sys.executable,'-I','-c',code],check=True)

def test_checksum_detects_changed_bytes(tmp_path):
    p=tmp_path/'file';p.write_bytes(b'a');before=checksum(p);p.write_bytes(b'b');assert checksum(p)!=before
