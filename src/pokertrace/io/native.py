from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import csv
import hashlib
import json
import re
import numpy as np


def safe_path(root, relative):
    p = PurePosixPath(relative)
    if not relative or p.is_absolute() or '..' in p.parts or '\\' in relative:
        raise ValueError('Unsafe dataset path: ' + str(relative))
    root = Path(root).resolve()
    target = (root / str(p)).resolve()
    if not target.is_relative_to(root):
        raise ValueError('Dataset path leaves root')
    return target


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _manifest(value):
    if isinstance(value, dict):
        return value
    p = Path(value)
    return json.loads((p / 'dataset_manifest.json' if p.is_dir() else p).read_text())


def list_takes(manifest, include_nonfinal=False):
    """Return take metadata, selecting finalized paper/additional captures by default."""
    return [dict(t) for t in _manifest(manifest)['takes']
            if include_nonfinal or t['release_status'] in ('paper', 'additional', 'finalized')]


def _take(root, take_id):
    candidates = [t for t in list_takes(root) if t['take_id'] == take_id]
    if len(candidates) != 1:
        raise ValueError('Unknown or nonfinal take ID: ' + take_id)
    return candidates[0]


def read_numeric_csv(path):
    with Path(path).open(newline='') as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames
        rows = list(reader)
    def number(value):
        if value is None or value.strip() == '': return np.nan
        if value.lower() in ('true', 'false'): return float(value.lower() == 'true')
        return float(value)
    return {name: np.array([number(row[name]) for row in rows], dtype=np.float64)
            for name in names}


def _decode(values):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in values]


@dataclass(frozen=True)
class Take:
    root: Path
    metadata: dict

    @property
    def path(self):
        return safe_path(self.root, self.metadata['payload_root'])

    @property
    def cameras(self):
        return json.loads((self.path / 'calibration/cameras.json').read_text())['cameras']

    @property
    def force(self):
        return read_numeric_csv(self.path / 'rig/force.csv')

    @property
    def pose(self):
        return read_numeric_csv(self.path / 'rig/rig_pose.csv')

    @property
    def timestamps(self):
        return read_numeric_csv(self.path / 'videos/timestamps.csv')

    def open_tracking(self, name='tracks_selected_100.h5'):
        """Return a context-managed h5py.File. No arrays loaded until requested."""
        import h5py
        if name not in ('sample_points.h5', 'tracks_selected_100.h5', 'tracks_all_candidates.h5', 'motion_scores.h5'):
            raise ValueError('Unknown tracking payload')
        return h5py.File(self.path / 'tracking' / name, 'r')

    def valid_xyz(self):
        """XYZ in metres plus finite validity mask. Missing points remain NaN."""
        with self.open_tracking() as h:
            xyz = h['xyz_triangulated'][()]
        return xyz, np.isfinite(xyz).all(axis=-1)


def read_take(root, take_id, verify=True):
    take = Take(Path(root).resolve(), _take(root, take_id))
    if verify:
        report = validate_take(root, take_id)
        if report['status'] != 'pass':
            raise ValueError('Invalid take: ' + '; '.join(report['errors']))
    return take


def validate_take(root, take_id, level='structural'):
    """Check hashes, native axes/timelines, IDs, rotations and indexing bounds.

    Optional video level fully decodes each MP4 with OpenCV. Physical quality
    exceptions are reported separately and never converted to a structural pass.
    """
    if level not in ('structural', 'video'): raise ValueError('Unknown validation level')
    import h5py
    meta = _take(root, take_id)
    take = Take(Path(root).resolve(), meta)
    errors = []; checks = []; decoded = {}
    def require(condition, message):
        if not condition: errors.append(message)
    try:
        for row in meta['files']:
            p = safe_path(root, row['path'])
            require(p.is_file(), 'Missing ' + row['path'])
            if p.is_file():
                require(p.stat().st_size == row['bytes'], 'Size mismatch ' + row['path'])
                require(checksum(p) == row['sha256'], 'SHA-256 mismatch ' + row['path'])
        checks.append('scientific_payload_sha256')
        ts, force, pose = take.timestamps, take.force, take.pose
        n = meta['frames']
        for label,table in [('timestamps',ts),('force',force),('pose',pose)]:
            require(all(len(v) == n for v in table.values()), label + ' row count')
            require(np.array_equal(table['frame'], np.arange(n)), label + ' frame indices')
            require(np.array_equal(table['timestamp'], ts['timestamp']), label + ' timestamps')
        require(np.all(np.diff(ts['timestamp']) > 0), 'Nonmonotonic timestamps')
        checks.append('full_timeline_alignment')
        with take.open_tracking('sample_points.h5') as sample, take.open_tracking() as selected, take.open_tracking('tracks_all_candidates.h5') as candidates:
            ids = sample['point_id'][()]
            selected_ids = selected['point_id'][()]
            require(len(ids) == meta['candidate_points'] and len(set(ids.tolist())) == len(ids), 'Candidate IDs')
            require(len(selected_ids) == meta['selected_points'] and len(set(selected_ids.tolist())) == len(selected_ids), 'Selected IDs')
            require(set(selected_ids.tolist()) <= set(ids.tolist()), 'Selected IDs not in candidates')
            for label,h,pcount in [('selected',selected,len(selected_ids)),('candidates',candidates,len(ids))]:
                serials = _decode(h['camera_serials'][()])
                require(serials == meta['camera_serials'], label + ' camera order')
                require(h['uv'].shape == (pcount,n,len(serials),2), label + ' UV shape')
                require(h['visibility'].shape == (pcount,n,len(serials)), label + ' visibility shape')
                require(int(h.attrs['start_frame']) == meta['tracking_start_frame'], label + ' tracking start')
            xyz = selected['xyz_triangulated'][()]
            require(xyz.shape == (len(selected_ids),n,3), 'XYZ shape')
        checks.append('tracking_axes_ids_missing_xyz')
        for serial,camera in take.cameras.items():
            transform = camera['T_world_from_cam']
            if isinstance(transform,dict): R=np.asarray(transform['R'])
            else: R=np.asarray(transform)[:3,:3]
            require(np.allclose(R.T @ R, np.eye(3), atol=1e-6) and np.isclose(np.linalg.det(R),1,atol=1e-6), 'Invalid camera rotation '+serial)
        mask = np.load(take.path/'scene/observed_surface_mask.npy',allow_pickle=False)
        anchor = json.loads((take.path/'scene/anchor_region.json').read_text())
        require(len(mask) == anchor['n_vertices_total'], 'Mesh mask indexed count')
        require(all(0 <= i < len(mask) for i in anchor['anchor_vertex_ids']), 'Anchor bounds')
        checks.append('rotations_mesh_index_bounds')
        if level == 'video':
            import cv2
            for p in sorted((take.path/'videos').glob('*.mp4')):
                cap=cv2.VideoCapture(str(p));frames=0
                while True:
                    ok,frame=cap.read()
                    if not ok:break
                    frames+=1
                    require(frame.shape[:2] == (480,640), 'Video dimensions '+p.name)
                cap.release();decoded[p.name]=frames
                require(frames == n,'Decoded frame count '+p.name)
            checks.append('full_video_decode')
    except (OSError,ValueError,KeyError,IndexError,TypeError) as exc:
        errors.append(type(exc).__name__ + ': ' + str(exc))
    return {'take_id':take_id,'status':'pass' if not errors else 'fail', 'level':level,
            'checks':checks,'errors':errors,'decoded_frames':decoded,
            'historical_quality':meta['validation'],
            'physical_acceptance':'Historical evidence only; no new capture or calibration certification'}


def download_take(repo_id, revision, take_id, local_dir=None):
    """Download one native take at an immutable Hub commit and verify it."""
    if not re.fullmatch(r'[0-9a-f]{40,64}', revision):
        raise ValueError('Use an immutable Hub commit SHA, not a moving branch/tag')
    from huggingface_hub import hf_hub_download, snapshot_download
    manifest_file=hf_hub_download(repo_id,'dataset_manifest.json',repo_type='dataset',revision=revision)
    metadata=_take(Path(manifest_file).parent,take_id)
    if local_dir is None: local_dir=Path.cwd() / 'pokertrace-data' / revision
    root=snapshot_download(repo_id,repo_type='dataset',revision=revision,local_dir=local_dir,
        allow_patterns=['dataset_manifest.json','metadata/files.jsonl',metadata['payload_root']+'/*'])
    return read_take(root,take_id,verify=True)
