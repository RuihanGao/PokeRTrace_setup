import importlib.util
from pathlib import Path
import sys
import types
import pytest
import pokertrace


def load_recorder(monkeypatch):
    # Only image-write dependency is stubbed; no camera/ROS code is imported.
    monkeypatch.setitem(sys.modules,'cv2',types.SimpleNamespace(imwrite=lambda *a:True))
    path=Path(pokertrace.__file__).parent/'_pipeline/scripts/multimodal_sync/multimodal_recorder.py'
    spec=importlib.util.spec_from_file_location('isolated_recorder',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def test_existing_capture_refused_before_any_write(tmp_path,monkeypatch):
    module=load_recorder(monkeypatch);p=tmp_path/'capture';p.mkdir();(p/'manifest.jsonl').write_text('historical\n')
    with pytest.raises(FileExistsError):module.MultimodalRecorder(str(p),['camera'])
    assert (p/'manifest.jsonl').read_text()=='historical\n'
    assert list(p.iterdir())==[p/'manifest.jsonl']


def test_new_capture_snapshots_metadata(tmp_path,monkeypatch):
    module=load_recorder(monkeypatch);p=tmp_path/'new'
    recorder=module.MultimodalRecorder(str(p),['camera'],camera_meta={'geometry_profile':{'id':'measured'}});recorder.close()
    assert (p/'manifest.jsonl').is_file() and 'measured' in (p/'camera_meta.json').read_text()
