"""Targeted pose-layer repair. Never runs tracking, mesh processing or package build.

reproject_dataset keeps the original sensor fields, baseline and contact classification;
only poses, world forces and contact geometry are replaced. A caller must write a sibling.
"""
import copy
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'multimodal_sync'))
import dataset_export as de
from playback_session import tactile_pose_for_row, world_rig_pose
import rig_geometry as rg
from multimodal_recorder import _pose_to_json


def reproject_dataset(dataset, rows, pose_field, lever_m, tactile_field=None):
    if len(rows) != len(dataset['frames']):
        raise ValueError('source/dataset frame count mismatch')
    result = copy.deepcopy(dataset)
    geometry = rg.tactile_point_in_rig_frame(lever_m)
    baseline = dataset['baseline_force_offset']
    for i, (row, old, frame) in enumerate(zip(rows, dataset['frames'], result['frames'])):
        if row['t'] != old['t']:
            raise ValueError(f'frame {i}: timestamp mismatch')
        forces = row.get('forces')
        calibrated = de.subtract_baseline_offset(forces, baseline)
        # Prove that the source samples/baseline reproduce the delivered sensor data.
        for key, expected in (
            ('force_xyz_sensor', de.force_xyz_sensor(forces)),
            ('force_on_object_sensor', de.force_on_object_sensor(forces)),
            ('force_xyz_sensor_calibrated', de.force_xyz_sensor(calibrated)),
            ('force_on_object_sensor_calibrated', de.force_on_object_sensor(calibrated))):
            actual = old[key]
            if ((actual is None) != (expected is None) or
                (actual is not None and not np.allclose(actual, expected, atol=1e-12, rtol=0))):
                raise ValueError(f'frame {i}: original sensor field {key} disagrees with source')
        rig = world_rig_pose(row, pose_field)
        tactile = tactile_pose_for_row(row, geometry, tactile_field, pose_field)
        frame['T_world_rig'] = _pose_to_json(rig)
        frame['T_world_tactile'] = _pose_to_json(tactile)
        frame['force_xyz_world'] = de.force_xyz_world(forces, tactile)
        frame['force_on_object_world'] = de.force_on_object_world(forces, tactile)
        frame['force_xyz_world_calibrated'] = de.force_xyz_world(calibrated, tactile)
        frame['force_on_object_world_calibrated'] = de.force_on_object_world(calibrated, tactile)
        frame['contact_point_raw'] = (tactile[1].tolist()
                                      if old['contact_flag'] and tactile is not None else None)
        frame['contact_point_snapped'] = None
    result['pose_provenance'] = {
        'rig_field': pose_field,
        'tactile_field': de.paired_tactile_field(pose_field, tactile_field),
        'T_rig_from_tactile': _pose_to_json(geometry),
        'contact_flags': 'preserved from original dataset; not recomputed',
        'baseline': 'original per-taxel baseline_force_offset; not re-estimated',
        'contact_geometry': 'selected tactile translation; no mesh snapping',
        'missing_pose': 'null; no raw fallback',
    }
    return result
