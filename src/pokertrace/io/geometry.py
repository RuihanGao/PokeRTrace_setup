"""Small CPU projection/correspondence helpers; no mesh reindexing."""
import numpy as np


def project_world(camera, xyz):
    """Project world metres into rectified pixels; invalid/behind-camera stays NaN."""
    transform=np.asarray(camera['T_world_from_cam'],dtype=float)
    intrinsic=np.asarray(camera['K_undistorted'],dtype=float)
    xyz=np.asarray(xyz,dtype=float)
    cam=(xyz-transform[:3,3]) @ transform[:3,:3]
    valid=np.isfinite(cam).all(axis=-1) & (cam[...,2]>0)
    uv=np.full(xyz.shape[:-1]+(2,),np.nan)
    homogeneous=cam[valid] @ intrinsic.T
    uv[valid]=homogeneous[:,:2]/homogeneous[:,2:3]
    return uv,valid


def paired_selected_ids(first, second):
    """Return shared point IDs and selected-row indices after checking rest geometry."""
    with first.open_tracking('sample_points.h5') as a, second.open_tracking('sample_points.h5') as b:
        if not np.array_equal(a['point_id'][()],b['point_id'][()]) or not np.array_equal(a['xyz_rest_world'][()],b['xyz_rest_world'][()]):
            raise ValueError('Candidate IDs/rest geometry differ; cross-take correspondence is not established')
    with first.open_tracking() as a,second.open_tracking() as b:
        return np.intersect1d(a['point_id'][()],b['point_id'][()],return_indices=True)
