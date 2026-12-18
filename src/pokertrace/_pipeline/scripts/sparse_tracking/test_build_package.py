"""Assert-based tests for build_package.py (no pytest in this env -- run
directly: `~/.sam2_venv/bin/python scripts/sparse_tracking/test_build_package.py`).

Only the pure-logic assembly helpers are tested here. `main`, the video
encoder and the `.h5` copier do real file I/O (reading the session's 227x3
PNGs, writing mp4s and HDF5) and are exercised by actually running the script
against the real session, the same convention every other step in this
pipeline uses (`render_overlays.py`, `select_final_points.py`, ...).

The README/legend assertions look tautological but are not: the legend text is
the *only* way a coauthor can interpret `tracking/overlays/`, and the three
documented caveats (the excluded camera, the all-NaN 3D rows, the vertex-count
trap) are each a defect someone already hit. Pinning them here means a future
edit to the README builder cannot quietly drop one.
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.append(os.path.dirname(__file__))
import build_package as bp


# ---------------------------------------------------------------- fixtures

def _frames(n=4):
    """Minimal dataset.json-shaped frames: rig pose present on 1 and 2 only,
    which is the real session's situation (184/227 frames have a pose)."""
    frames = []
    for i in range(n):
        posed = i in (1, 2)
        frames.append({
            't': 1000.0 + 0.1 * i,
            'T_world_rig': ({'R': np.eye(3).tolist(), 't': [0.1 * i, 0.2, 0.3]}
                            if posed else None),
            'force_on_object_world_calibrated': ([0.0, 0.0, -0.5 * i] if posed else None),
            'force_on_object_sensor_calibrated': [0.0, 0.0, 0.5 * i],
            'contact_flag': i == 2,
            'contact_point_raw': ([0.01, 0.02, 0.03] if i == 2 else None),
        })
    return frames


def _calib():
    """The real `calib_param_<serial>.json` schema: every block is a dict of
    named scalars, not a matrix. An earlier version of this fixture used
    matrices, which let every assertion below pass against code that crashed on
    the first real file -- so the shape of the fixture is itself load-bearing."""
    return {
        'intrinsics': {'fx': 600.0, 'fy': 601.0, 'cx': 320.0, 'cy': 240.0},
        'distortion': {'k1': 26.9, 'k2': 188.8, 'p1': -0.0011, 'p2': -0.0015,
                       'k3': -839.6, 'k4': 27.1, 'k5': 182.7, 'k6': -821.8},
        'optimal_intrinsics': {'fx': 590.0, 'fy': 591.0, 'cx': 318.0, 'cy': 242.0},
        'roi': {'x': 11, 'y': 7, 'w': 557, 'h': 465},
    }


def _calib_args(excluded=False, R=None, t=None):
    """(K_raw, dist, K_opt, image_size, excluded, roi) for camera_entry."""
    c = _calib()
    i, o = c['intrinsics'], c['optimal_intrinsics']
    K = np.array([[i['fx'], 0.0, i['cx']], [0.0, i['fy'], i['cy']], [0.0, 0.0, 1.0]])
    K_opt = np.array([[o['fx'], 0.0, o['cx']], [0.0, o['fy'], o['cy']], [0.0, 0.0, 1.0]])
    dist = np.array([c['distortion'][k] for k in bp.DISTORTION_KEYS])
    return dict(K_raw=K, dist=dist, K_opt=K_opt, image_size=[640, 480],
                excluded=excluded, roi=c['roi'])


def _write_calib(tmpdir, serial):
    os.makedirs(tmpdir, exist_ok=True)
    with open(os.path.join(tmpdir, f'calib_param_{serial}.json'), 'w') as fh:
        json.dump(_calib(), fh)
    return tmpdir


def test_load_calibration_reads_the_real_json_schema():
    """Regression for the fixture bug above: the loader must cope with the
    dict-of-scalars layout the calibration files actually use."""
    import tempfile
    d = _write_calib(os.path.join(tempfile.mkdtemp(), 'calib'), 'cam')
    K, dist, K_opt, roi = bp.load_calibration('cam', calib_dir=d)
    assert K.shape == (3, 3) and np.isclose(K[0, 0], 600.0) and np.isclose(K[1, 2], 240.0)
    assert np.isclose(K_opt[0, 0], 590.0)
    assert roi['w'] == 557


def test_load_calibration_orders_distortion_the_way_opencv_wants():
    """(k1,k2,p1,p2,k3,k4,k5,k6), NOT the JSON's key order. Getting this wrong
    would rectify the packaged video differently from the pixels the tracks'
    `uv` coordinates refer to -- a silent, few-pixel misalignment with no error
    anywhere. Pinned against the same tuple run_cotracker.py rectified with."""
    import tempfile
    d = _write_calib(os.path.join(tempfile.mkdtemp(), 'calib'), 'cam')
    _, dist, _, _ = bp.load_calibration('cam', calib_dir=d)
    assert bp.DISTORTION_KEYS == ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6')
    assert np.allclose(dist, [26.9, 188.8, -0.0011, -0.0015, -839.6, 27.1, 182.7, -821.8])


def test_load_calibration_matches_run_cotracker_on_the_real_files():
    """The strongest available check that the packaged rectification is the one
    the tracks were made with: compare against the real calibration file the
    pipeline actually used, coefficient for coefficient."""
    serial = '104122064031'
    path = os.path.join(bp.CALIB_DIR, f'calib_param_{serial}.json')
    if not os.path.exists(path):
        return
    with open(path) as fh:
        raw = json.load(fh)
    K, dist, K_opt, _ = bp.load_calibration(serial)
    assert np.isclose(K[0, 0], raw['intrinsics']['fx'])
    assert np.isclose(K_opt[1, 2], raw['optimal_intrinsics']['cy'])
    assert np.allclose(dist, [raw['distortion'][k] for k in
                              ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6')])


# ------------------------------------------------------- rotation / poses

def test_quaternion_from_matrix_round_trips():
    rng = np.random.default_rng(0)
    for _ in range(5):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1.0
        back = bp.matrix_from_quaternion(bp.quaternion_from_matrix(q))
        assert np.allclose(back, q, atol=1e-9)


def test_quaternion_is_xyzw_order():
    """Pinned because the repo's other quaternion code (rig_kalman via
    tf.transformations) is [x, y, z, w] too -- a package that silently shipped
    [w, x, y, z] would be read wrong by every existing consumer."""
    q = bp.quaternion_from_matrix(np.eye(3))
    assert np.allclose(q, [0.0, 0.0, 0.0, 1.0]), q


def test_rig_pose_rows_keeps_one_row_per_frame_even_when_the_pose_is_missing():
    """The rig is only tracked in 184/227 frames. Emitting only the posed rows
    would make CSV row N stop meaning frame N, which silently misaligns the
    poses against the tracking arrays."""
    rows = bp.rig_pose_rows(_frames(4))
    assert len(rows) == 4
    assert [int(r[0]) for r in rows] == [0, 1, 2, 3]


def test_rig_pose_rows_writes_nan_not_zero_for_a_missing_pose():
    """Zero is a *valid* translation and the identity is a valid rotation, so
    a missing pose must be NaN -- a consumer that averages a column of zeros
    would get a plausible, wrong answer with no warning."""
    rows = bp.rig_pose_rows(_frames(4))
    assert all(np.isnan(v) for v in rows[0][2:])
    assert not any(np.isnan(v) for v in rows[1][2:])


def test_rig_pose_rows_preserves_the_original_timestamp():
    rows = bp.rig_pose_rows(_frames(4))
    assert rows[2][1] == 1000.2


def test_rig_pose_rows_translation_matches_the_source():
    rows = bp.rig_pose_rows(_frames(4))
    assert np.allclose(rows[1][2:5], [0.1, 0.2, 0.3])


# ------------------------------------------------------------------ force

def test_force_rows_uses_the_on_object_world_convention_by_default():
    """Constraint #2 of the plan: `force_on_object_*` is the convention the
    deformation pipeline needs; the raw sensor-reaction convention has the
    opposite sign and must not be shipped as if it were the same thing."""
    rows = bp.force_rows(_frames(4))
    assert bp.DEFAULT_FORCE_KEY == 'force_on_object_world_calibrated'
    assert np.allclose(rows[2][2:5], [0.0, 0.0, -1.0])


def test_force_rows_carries_the_contact_flag_and_contact_point():
    rows = bp.force_rows(_frames(4))
    contact = rows[2]
    assert bool(contact[5]) is True
    assert np.allclose(contact[6:9], [0.01, 0.02, 0.03])


def test_force_rows_nans_a_contact_point_that_was_never_solved():
    """127/227 frames have a contact point but 138 are contact-flagged, so
    `contact_flag=True` with an unsolved point is a real state in this session."""
    rows = bp.force_rows(_frames(4))
    assert all(np.isnan(v) for v in rows[0][6:9])


def test_force_rows_keeps_one_row_per_frame():
    assert len(bp.force_rows(_frames(4))) == 4


# ------------------------------------------------------------- timestamps

def test_timestamps_rows_start_relative_time_at_zero():
    rows = bp.timestamps_rows(_frames(4))
    assert rows[0][2] == 0.0
    assert np.isclose(rows[3][2], 0.3)


def test_timestamps_rows_are_monotonic():
    rows = bp.timestamps_rows(_frames(4))
    assert all(rows[i][1] < rows[i + 1][1] for i in range(len(rows) - 1))


# ------------------------------------------------- dropping the bad camera

def _tracks(n_points=3, n_frames=5, serials=('a', 'b', 'c')):
    n_cam = len(serials)
    rng = np.random.default_rng(1)
    return {
        'uv': rng.normal(size=(n_points, n_frames, n_cam, 2)),
        'visibility': rng.random((n_points, n_frames, n_cam)) > 0.5,
        'confidence': rng.random((n_points, n_frames, n_cam)),
        'reprojection_error': rng.random((n_points, n_frames, n_cam)),
        'triangulation_valid': rng.random((n_points, n_frames)) > 0.5,
        'point_id': np.arange(n_points),
        'camera_serials': np.array([s.encode() for s in serials]),
    }


def test_drop_cameras_removes_the_column_and_the_serial():
    arrays = _tracks()
    out, serials = bp.drop_cameras(arrays, ['a', 'b', 'c'], ['b'])
    assert serials == ['a', 'c']
    assert out['uv'].shape == (3, 5, 2, 2)
    assert [s.decode() for s in out['camera_serials']] == ['a', 'c']


def test_drop_cameras_keeps_the_surviving_columns_bit_identical():
    """The package must not be a re-derivation of the tracks -- it is the same
    numbers with one column removed, so a collaborator can diff it against
    `tracking/tracks_selected_100.h5` in this repo."""
    arrays = _tracks()
    out, _ = bp.drop_cameras(arrays, ['a', 'b', 'c'], ['b'])
    assert np.array_equal(out['uv'][:, :, 0], arrays['uv'][:, :, 0])
    assert np.array_equal(out['uv'][:, :, 1], arrays['uv'][:, :, 2])
    assert np.array_equal(out['visibility'][:, :, 1], arrays['visibility'][:, :, 2])


def test_drop_cameras_leaves_arrays_without_a_camera_axis_untouched():
    arrays = _tracks()
    out, _ = bp.drop_cameras(arrays, ['a', 'b', 'c'], ['b'])
    assert np.array_equal(out['triangulation_valid'], arrays['triangulation_valid'])
    assert np.array_equal(out['point_id'], arrays['point_id'])


def test_drop_cameras_raises_on_a_serial_that_is_not_there():
    """A typo'd serial must not silently no-op -- that would ship the excluded
    camera's table-tracking pixels into the deliverable, which is precisely
    what Step 10 decided against."""
    arrays = _tracks()
    try:
        bp.drop_cameras(arrays, ['a', 'b', 'c'], ['145522066514'])
    except ValueError as exc:
        assert '145522066514' in str(exc)
    else:
        raise AssertionError('expected ValueError for an absent serial')


def test_drop_cameras_refuses_to_drop_every_camera():
    arrays = _tracks()
    try:
        bp.drop_cameras(arrays, ['a', 'b', 'c'], ['a', 'b', 'c'])
    except ValueError:
        pass
    else:
        raise AssertionError('expected ValueError when nothing would be left')


def test_drop_cameras_is_a_no_op_when_nothing_is_excluded():
    arrays = _tracks()
    out, serials = bp.drop_cameras(arrays, ['a', 'b', 'c'], [])
    assert serials == ['a', 'b', 'c']
    assert np.array_equal(out['uv'], arrays['uv'])


# ------------------------------------------------------------ calibration

def test_camera_entry_builds_a_4x4_world_from_cam_transform():
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t = np.array([0.1, 0.2, 0.3])
    entry = bp.camera_entry('104122064031', R, t, **_calib_args())
    T = np.array(entry['T_world_from_cam'])
    assert T.shape == (4, 4)
    assert np.allclose(T[:3, :3], R)
    assert np.allclose(T[:3, 3], t)
    assert np.allclose(T[3], [0.0, 0.0, 0.0, 1.0])


def test_camera_entry_transform_maps_a_camera_point_into_the_world():
    """Names the direction rather than trusting it: T_world_from_cam applied to
    a camera-frame point must give R @ p + t, which is what `T_A_from_B maps
    B -> A` means in the README."""
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t = np.array([0.1, 0.2, 0.3])
    entry = bp.camera_entry('cam', R, t, **_calib_args())
    T = np.array(entry['T_world_from_cam'])
    p_cam = np.array([1.0, 2.0, 3.0])
    assert np.allclose((T @ np.append(p_cam, 1.0))[:3], R @ p_cam + t)


def test_camera_entry_ships_the_undistorted_k_that_matches_the_tracks():
    """`uv` in every tracking array is in rectified pixels produced with
    `optimal_intrinsics` -- shipping only the raw K would put every reprojection
    a few pixels off with no error message."""
    entry = bp.camera_entry('cam', np.eye(3), np.zeros(3), **_calib_args())
    K = np.array(entry['K_undistorted'])
    assert np.allclose([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], [590.0, 591.0, 318.0, 242.0])
    assert entry['images_are_undistorted'] is True


def test_camera_entry_keeps_the_raw_intrinsics_and_distortion_too():
    entry = bp.camera_entry('cam', np.eye(3), np.zeros(3), **_calib_args())
    assert np.isclose(entry['K_raw'][0][0], 600.0)
    assert len(entry['distortion_coefficients']) == 8
    assert entry['distortion_model'] == bp.DISTORTION_MODEL


def test_camera_entry_marks_the_excluded_camera_and_says_why():
    entry = bp.camera_entry('145522066514', np.eye(3), np.zeros(3),
                            **_calib_args(excluded=True))
    assert entry['excluded_from_tracking'] is True
    assert 'saturation' in entry['note'].lower() or 'table' in entry['note'].lower()


def test_camera_entry_does_not_flag_a_good_camera():
    entry = bp.camera_entry('104122064031', np.eye(3), np.zeros(3), **_calib_args())
    assert entry['excluded_from_tracking'] is False
    assert entry.get('note', '') == ''


def test_world_frame_entry_names_the_camera_the_world_frame_is():
    """`board_pose` in this session's dataset.json is all-None, so the world
    frame is *not* the ChArUco board frame the plan's Step 0 assumed -- it is
    the first camera's optical frame. Shipping the wrong claim here would
    silently rotate every downstream result."""
    entry = bp.world_frame_entry('104122064031', {'s': 1.0, 'R': np.eye(3).tolist(),
                                                  't': [0.0, 0.0, 0.0]})
    assert entry['world_frame'] == '104122064031'
    assert 'optical frame' in entry['definition']


def test_world_frame_entry_carries_the_mesh_similarity_transform():
    T = {'s': 1.0155925887417694, 'R': np.eye(3).tolist(), 't': [1.0, 2.0, 3.0]}
    entry = bp.world_frame_entry('cam', T)
    assert np.isclose(entry['T_world_from_scan']['scale'], 1.0155925887417694)
    assert np.allclose(entry['T_world_from_scan']['t'], [1.0, 2.0, 3.0])


def test_world_frame_entry_flags_that_the_scan_transform_is_a_similarity():
    """s != 1 -- a consumer that treats it as a rigid 4x4 gets a mesh that is
    1.6% too small."""
    entry = bp.world_frame_entry('cam', {'s': 1.0156, 'R': np.eye(3).tolist(),
                                         't': [0.0, 0.0, 0.0]})
    assert entry['T_world_from_scan']['is_similarity'] is True


# ------------------------------------------------------------ table plane

def _anchor():
    return {
        'plane_point': [0.1, -0.09, 0.68],
        'plane_normal': [-0.10793224310368678, -0.4326169795055031, -0.8950939503438406],
        'n_vertices_total': 3235,
        'anchor_vertex_ids': [1, 2, 3],
        'method': 'automatic',
    }


def test_table_plane_entry_normalizes_the_normal():
    entry = bp.table_plane_entry({**_anchor(), 'plane_normal': [0.0, 0.0, 3.0]})
    assert np.allclose(entry['normal'], [0.0, 0.0, 1.0])


def test_table_plane_entry_keeps_the_plane_point():
    entry = bp.table_plane_entry(_anchor())
    assert np.allclose(entry['point'], [0.1, -0.09, 0.68])


def test_table_plane_entry_raises_when_the_plane_is_missing():
    try:
        bp.table_plane_entry({'plane_point': None, 'plane_normal': None})
    except ValueError:
        pass
    else:
        raise AssertionError('expected ValueError for a missing plane')


def test_table_plane_entry_reports_the_plane_offset_consistently():
    """d is stored so `n . x + d = 0` holds for the plane point -- a consumer
    should not have to guess the sign convention."""
    entry = bp.table_plane_entry(_anchor())
    n = np.array(entry['normal'])
    p = np.array(entry['point'])
    assert np.isclose(n @ p + entry['d'], 0.0, atol=1e-12)


# ------------------------------------------------------- README and legend

def test_overlay_legend_explains_every_drawn_artifact():
    """The user's explicit Step 10 requirement: the montage and zoom contact
    sheet are useless to a coauthor without this. Each phrase below maps to one
    thing actually drawn by render_overlays.py."""
    legend = bp.overlay_legend_markdown().lower()
    for phrase in ('filled disc', 'hollow ring', 'white outline', 'trail',
                   'contact point', 'point_id'):
        assert phrase in legend, phrase


def test_overlay_legend_says_the_trail_length_and_that_gaps_are_not_bridged():
    legend = bp.overlay_legend_markdown().lower()
    assert '12' in legend
    assert 'gap' in legend


def test_readme_documents_the_units_and_transform_convention():
    text = bp.readme_markdown(_readme_facts()).lower()
    for phrase in ('meters', 'newtons', 'seconds', 't_a_from_b'):
        assert phrase in text, phrase


def test_readme_documents_the_distortion_model_and_that_images_are_rectified():
    text = bp.readme_markdown(_readme_facts()).lower()
    assert bp.DISTORTION_MODEL.lower() in text
    assert 'undistort' in text or 'rectif' in text


def test_readme_carries_the_excluded_camera_caveat():
    text = bp.readme_markdown(_readme_facts())
    assert '145522066514' in text
    assert 'exclud' in text.lower()


def test_readme_warns_that_a_third_of_the_points_have_no_3d_track():
    """Step 10's carry-over: 36/100 selected points are single-camera, so
    `xyz_triangulated` is legitimately all-NaN for them. A consumer that
    assumes 3D everywhere silently drops a third of the set."""
    text = bp.readme_markdown(_readme_facts())
    assert 'xyz_triangulated' in text
    assert 'nan' in text.lower()
    assert 'motion_score_source' in text


def test_readme_embeds_the_overlay_legend():
    facts = _readme_facts()
    assert bp.overlay_legend_markdown().strip() in bp.readme_markdown(facts)


def test_readme_warns_about_the_observed_surface_vertex_count_trap():
    """`plush_template_world.obj` writes 3248 vertices but reads back 3235 with
    Open3D post-processing on, and the observed-surface mask and anchor vertex
    ids are indexed against the *read-back* ordering. This has already broken
    one step in this pipeline."""
    text = bp.readme_markdown(_readme_facts())
    assert '3235' in text and 'post_processing' in text.lower().replace('-', '_')


def test_readme_reports_the_real_counts_it_was_given_rather_than_hardcoding():
    facts = _readme_facts()
    facts['n_selected'] = 42
    facts['n_image_sourced'] = 7
    text = bp.readme_markdown(facts)
    assert '42' in text and '7' in text


def _readme_facts():
    return {
        'package_name': 'c9_poke_v1',
        'session': 'c9_poke_session_20260821_v2_final_20260824_smoothed_trimmed',
        'n_frames': 227,
        'start_frame': 12,
        'contact_frame': 72,
        'fps': 9.3,
        'serials': ['104122064031', '104122064169', '145522066514'],
        'tracking_serials': ['104122064031', '104122064169'],
        'excluded_serials': ['145522066514'],
        'world_serial': '104122064031',
        'image_size': [640, 480],
        'n_selected': 100,
        'n_image_sourced': 36,
        'n_candidates': 400,
        'n_rig_posed': 184,
        'n_contact': 138,
        'n_contact_point': 127,
        'n_poke_events': 4,
        'median_snap_distance_m': None,
        'n_template_vertices': 3235,
        'n_anchor_vertices': 360,
        'force_key': bp.DEFAULT_FORCE_KEY,
        'contact_key': 'contact_point_raw',
    }



# ---- all-candidates source selection (added 2026-10-11) ----
#
# build_package hardcoded C9's `tracks_excl1455.h5`, so it could not package a
# session with NO excluded camera -- i.e. it could not package a capture better
# than C9's. C10 excludes nothing (its 145522066514 scores best on the seed
# saturation test, 188 vs 148/155).


def test_no_exclusion_uses_the_plain_all_candidates_file():
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, bp.ALL_CANDIDATES_NAME), 'w').close()
        got = bp.resolve_all_candidates_source(d, [])
        assert got == os.path.join(d, bp.ALL_CANDIDATES_NAME), got


def test_no_exclusion_ignores_a_stale_excluded_variant():
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, bp.ALL_CANDIDATES_NAME), 'w').close()
        open(os.path.join(d, bp.EXCLUDED_CANDIDATES_NAME), 'w').close()
        got = bp.resolve_all_candidates_source(d, [])
        assert got.endswith(bp.ALL_CANDIDATES_NAME), got


def test_exclusion_requires_the_retriangulated_variant():
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, bp.EXCLUDED_CANDIDATES_NAME), 'w').close()
        got = bp.resolve_all_candidates_source(d, ['145522066514'])
        assert got.endswith(bp.EXCLUDED_CANDIDATES_NAME), got


def test_exclusion_without_the_variant_fails_loudly():
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, bp.ALL_CANDIDATES_NAME), 'w').close()
        try:
            bp.resolve_all_candidates_source(d, ['145522066514'])
        except IOError as exc:
            # Dropping 2D columns afterwards is NOT equivalent: the 3D points
            # were already contaminated by the excluded camera.
            assert 're-triangulated' in str(exc), str(exc)
            assert '--exclude-cameras' in str(exc), str(exc)
        else:
            raise AssertionError('silently shipped contaminated 3D points')



# ---- README must not hardcode C9's facts (added 2026-10-11) ----
#
# The generator carried C9 constants in prose: "a single short poke", "a third
# of the points", "only 127 have a point", and it emitted C9's excluded-camera
# note even when nothing was excluded. Shipped to collaborators those are
# false statements about the data in the package.


def test_readme_reports_this_sessions_contact_point_count():
    f = _readme_facts(); f['n_contact'] = 722; f['n_contact_point'] = 722
    text = bp.readme_markdown(f)
    assert '722 frames' in text and '722 carry a point' in text, 'must use the session counts'
    assert 'only 127 have a point' not in text


def test_readme_omits_the_excluded_camera_note_when_nothing_is_excluded():
    f = _readme_facts(); f['excluded_serials'] = []
    f['tracking_serials'] = ['104122064031', '104122064169', '145522066514']
    text = bp.readme_markdown(f)
    assert 'No camera is excluded' in text
    assert 'saturation 22' not in text, "must not claim a camera failed when none did"
    assert 'is excluded from every tracking array' not in text


def test_readme_keeps_the_excluded_camera_note_when_one_is_excluded():
    text = bp.readme_markdown(_readme_facts())
    assert 'saturation 22' not in text, 'historical C9 statistics must not be copied into another take'
    assert '145522066514` is excluded' in text


def test_readme_single_view_fraction_is_computed_not_hardcoded():
    f = _readme_facts(); f['n_image_sourced'] = 17; f['n_selected'] = 100
    text = bp.readme_markdown(f)
    assert '17%' in text, 'must compute the fraction from the counts'
    assert 'a third of the' not in text


def test_readme_poke_count_is_computed():
    f = _readme_facts(); f['n_poke_events'] = 5
    text = bp.readme_markdown(f)
    assert '5 poke(s)' in text
    assert 'A single short poke' not in text


def test_readme_snapped_note_reports_the_measured_distance():
    f = _readme_facts(); f['median_snap_distance_m'] = 0.0344
    text = bp.readme_markdown(f)
    assert '34 mm' in text
    assert '36 cm' not in text



def test_count_poke_events_ignores_flag_flicker():
    # The real 2026-10-11 run lengths: five pokes plus one 2-frame blip.
    flags = []
    for n, v in ((20, False), (181, True), (10, False), (139, True), (10, False),
                 (2, True), (10, False), (140, True), (10, False), (112, True),
                 (10, False), (148, True), (20, False)):
        flags += [v] * n
    assert bp.count_poke_events(flags) == 5, bp.count_poke_events(flags)
    # a naive rising-edge count would say 6
    naive = sum(1 for i, v in enumerate(flags) if v and not (i and flags[i - 1]))
    assert naive == 6


def test_count_poke_events_edges_and_empty():
    assert bp.count_poke_events([]) == 0
    assert bp.count_poke_events([False] * 10) == 0
    assert bp.count_poke_events([True] * 10) == 1          # run reaching the end
    assert bp.count_poke_events([True, True]) == 0         # below min_run
    assert bp.count_poke_events([True, True], min_run=2) == 1


# ------------------------------------------------ write_csv number formatting
# `np.float64` subclasses `float`, so it took write_csv's `repr` branch. Under
# numpy 1.x that was harmless; numpy 2 changed the scalar repr to
# `np.float64(0.5)`, so c10_poke_v1 shipped 956 unparseable rows in each of
# rig_pose.csv and force.csv (c9 was built under numpy 1.24 and is clean).
# These tests pin the output as plain numeric literals regardless of numpy
# version, and they fail on numpy 1.x too if the coercion is ever removed,
# because they assert on the value type rather than on the numpy repr.

def _write_and_read(rows, header=('a', 'b')):
    import csv as _csv
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'out.csv')
        bp.write_csv(path, list(header), rows)
        with open(path) as fh:
            return list(_csv.reader(fh))[1:]


def test_write_csv_emits_plain_floats_for_numpy_scalars():
    out = _write_and_read([[np.float64(-0.0847397305113892), np.float64(0.5)]])
    assert 'np.float64' not in ''.join(out[0]), out[0]
    assert float(out[0][0]) == -0.0847397305113892
    assert float(out[0][1]) == 0.5


def test_write_csv_emits_plain_ints_for_numpy_ints():
    out = _write_and_read([[np.int64(1), np.int32(0)]])
    assert out[0] == ['1', '0'], out[0]


def test_write_csv_round_trips_full_float_precision():
    # repr (not str-with-%g) was chosen originally to keep every bit; the
    # coercion must not quietly truncate.
    v = np.float64(0.1) + np.float64(0.2)            # 0.30000000000000004
    out = _write_and_read([[v, float(v)]])
    assert float(out[0][0]) == float(v), out[0]
    assert out[0][0] == out[0][1], out[0]


def test_write_csv_still_blanks_numpy_nan():
    out = _write_and_read([[np.float64('nan'), float('nan')]])
    assert out[0] == ['', ''], out[0]


def test_write_csv_leaves_strings_alone():
    out = _write_and_read([['raw', '']])
    assert out[0] == ['raw', ''], out[0]


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items())
             if name.startswith('test_') and callable(obj)]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
