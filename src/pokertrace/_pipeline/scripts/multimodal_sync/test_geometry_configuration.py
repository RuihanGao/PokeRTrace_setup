"""Physical datum configuration must drive contact and CAD without changing C9."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'rig_tracking'))
import scene_visualizer_3d as scene
import dataset_export
import scene_export_threejs
try:
    import geometry_config
except ImportError:
    geometry_config = None

class GeometryConfiguration(unittest.TestCase):
    def setUp(self):
        self.config = {'schema_version': 1, 'profile_id': 'test-ring-gap',
            'tactile_offset_m': .1438611652270083,
            'cap_origin_to_contact_m': .0157,
            'sensor_to_rig_rotation': np.eye(3).tolist(),
            'measurement_chain_mm': {'rig_center_to_marker_ring_bottom': 8.1611652270083,
                'ring_gap': 120., 'cap_ring_top_to_broad_face': 11.,
                'broad_face_to_contact': 4.7}}
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'geometry.json'
        self.addCleanup(self.tmp.cleanup)
    def resolve(self, explicit=None):
        self.assertIsNotNone(geometry_config, 'shared geometry configuration loader missing')
        self.path.write_text(json.dumps(self.config))
        return geometry_config.resolve_geometry(str(self.path), explicit)
    def test_measurement_chain_and_config_selected(self):
        offset, cap, data = self.resolve()
        self.assertAlmostEqual(offset, .1438611652270083)
        self.assertAlmostEqual(cap, .0157)
        self.assertEqual(data, self.config)
    def test_contradictory_explicit_offset_rejected(self):
        with self.assertRaisesRegex(ValueError, 'conflict'):
            self.resolve(.14486)
    def test_chain_disagreement_rejected(self):
        self.config['measurement_chain_mm']['ring_gap'] = 121.
        with self.assertRaisesRegex(ValueError, 'chain'):
            self.resolve()
    def test_invalid_and_unsupported_values_rejected(self):
        original = copy.deepcopy(self.config)
        for value in (float('nan'), -.1):
            self.config = copy.deepcopy(original)
            self.config['tactile_offset_m'] = value
            with self.assertRaises(ValueError): self.resolve()
        self.config = original
        self.config['sensor_to_rig_rotation'] = np.diag([-1., -1., 1.]).tolist()
        with self.assertRaisesRegex(ValueError, 'rotation'): self.resolve()
    def test_cap_face_and_groove_stay_above_contact(self):
        L = self.config['tactile_offset_m']
        actual = scene.cap_mesh_verts_to_rig_frame(np.array([[0,0,0], [0,0,.011], [0,0,.013]]),
                    tactile_offset_m=L, cap_origin_to_contact_m=.0157)
        np.testing.assert_allclose(actual[:, 2], -L + np.array([.0157, .0047, .0027]), atol=1e-12)
    def test_legacy_cap_default_preserved(self):
        result = scene.cap_mesh_verts_to_rig_frame(np.array([[0,0,.013]]), tactile_offset_m=.1422)
        np.testing.assert_allclose(result, [[0,0,-.1422]], atol=1e-12)
    def test_exporter_clis_accept_shared_config(self):
        for module, argv in [(dataset_export, ['--session', 'session']),
                             (scene_export_threejs, ['session', '--output', 'out.html'])]:
            with patch.object(sys, 'argv', ['program'] + argv + ['--geometry-config', str(self.path)]):
                self.assertEqual(module.parse_args().geometry_config, str(self.path))

if __name__ == '__main__': unittest.main()
