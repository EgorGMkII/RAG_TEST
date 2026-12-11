import json
from io import BytesIO

import pytest

import rubq_eval.download as download


class Response(BytesIO):
    status = 200


def test_download_cache_hashes_and_timeout(tmp_path, monkeypatch):
    calls = []

    def request(url, timeout):
        calls.append((url, timeout))
        return Response(b'[{"uid": 8}]')

    monkeypatch.setattr(download, "urlopen", request)
    manifest = download.download_rubq(tmp_path, timeout=9)
    assert len(calls) == 3
    assert all(timeout == 9 for _, timeout in calls)
    assert len(manifest["files"]) == 3
    download.download_rubq(tmp_path)
    assert len(calls) == 3
    path = tmp_path / "RuBQ_2.0_dev.json"
    path.write_text("[]", encoding="utf-8")
    download.download_rubq(tmp_path)
    assert len(calls) == 4  # valid JSON with an invalid checksum is also repaired
    assert download.sha256_file(path) == manifest["files"][path.name]["sha256"]


@pytest.mark.parametrize("failure", ["json", "http", "network", "replace"])
def test_failure_never_corrupts_existing_target(tmp_path, monkeypatch, failure):
    path = tmp_path / "RuBQ_2.0_paragraphs.json"
    original = b'[{"uid": 23}]'
    path.write_bytes(original)

    def request(url, timeout):
        if failure == "network":
            raise TimeoutError("timeout")
        response = Response(b"broken JSON" if failure == "json" else b"[]")
        if failure == "http":
            response.status = 503
        return response

    monkeypatch.setattr(download, "urlopen", request)
    if failure == "replace":
        def failed_replace(*args):
            raise OSError("replace failed")
        monkeypatch.setattr("retrieval.files.os.replace", failed_replace)
    with pytest.raises((ValueError, OSError)):
        download.download_rubq(tmp_path, force=True)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_corrupt_json_is_redownloaded(tmp_path, monkeypatch):
    path = tmp_path / "RuBQ_2.0_dev.json"
    path.write_bytes(b"not JSON")
    monkeypatch.setattr(download, "urlopen", lambda *args, **kwargs: Response(b"[]"))
    download.download_rubq(tmp_path)
    assert json.loads(path.read_bytes()) == []
