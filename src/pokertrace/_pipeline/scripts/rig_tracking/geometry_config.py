"""Explicit physical rig profile; historical recordings keep their own geometry."""
import json
import math
from pathlib import Path
import numpy as np

CURRENT_GEOMETRY_CONFIG = Path(__file__).resolve().parent / 'config' / 'current_geometry.json'

def resolve_geometry(config_path=None, tactile_offset_m=None, legacy_default=None):
    """Return (axial lever, cap CAD-origin-to-contact distance, profile).

    A profile is opt-in for legacy entrypoints. Current capture/processing recipes
    use CURRENT_GEOMETRY_CONFIG explicitly; conflicting numeric overrides fail.
    The cap CAD origin is the open ring edge, not the physical sensing surface.
    """
    if config_path is None:
        value = legacy_default if tactile_offset_m is None else tactile_offset_m
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError('tactile offset must be finite and positive')
        return value, .013, None
    with open(config_path) as stream:
        data = json.load(stream)
    if data['schema_version'] != 1:
        raise ValueError('unsupported geometry configuration schema')
    offset = float(data['tactile_offset_m'])
    cap = float(data['cap_origin_to_contact_m'])
    if not all(math.isfinite(x) and x > 0 for x in (offset, cap)):
        raise ValueError('geometry lengths must be finite and positive')
    rotation = np.asarray(data['sensor_to_rig_rotation'], dtype=float)
    if rotation.shape != (3, 3) or not np.allclose(rotation, np.eye(3), atol=1e-12, rtol=0):
        raise ValueError('this axial geometry profile supports identity sensor rotation only')
    chain = data['measurement_chain_mm']
    names = ('rig_center_to_marker_ring_bottom', 'ring_gap',
             'cap_ring_top_to_broad_face', 'broad_face_to_contact')
    values = [float(chain[k]) for k in names]
    if not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError('measurement chain contains invalid lengths')
    if abs(sum(values) / 1000 - offset) > 1e-12 or abs(sum(values[2:]) / 1000 - cap) > 1e-12:
        raise ValueError('geometry does not match its physical measurement chain')
    if tactile_offset_m is not None and (not math.isfinite(tactile_offset_m) or
                                         abs(tactile_offset_m - offset) > 1e-12):
        raise ValueError('explicit tactile offset conflicts with geometry configuration')
    return offset, cap, data
