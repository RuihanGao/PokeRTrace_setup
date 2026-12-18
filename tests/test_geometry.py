import numpy as np
from pokertrace.io.geometry import project_world

def test_projection_uses_inverse_extrinsic_and_preserves_missing():
    T=np.eye(4);T[:3,3]=[1,2,3]
    camera={'T_world_from_cam':T.tolist(),'K_undistorted':[[100,0,50],[0,100,60],[0,0,1]]}
    uv,valid=project_world(camera,[[1,2,5],[2,2,5],[1,2,2],[np.nan,2,5]])
    np.testing.assert_allclose(uv[:2],[[50,60],[100,60]])
    assert valid.tolist()==[True,True,False,False] and np.isnan(uv[2:]).all()
