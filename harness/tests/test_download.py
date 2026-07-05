import sys
import types

import pytest

from r2r.download import download


class RemoteProtocolError(Exception):
    pass


def _install_fake_hf(monkeypatch, snapshot_download):
    module = types.ModuleType("huggingface_hub")
    module.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)


def test_download_retries_transient_error(tmp_path, monkeypatch):
    calls = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RemoteProtocolError("peer closed connection")
        return str(tmp_path / "ok")

    _install_fake_hf(monkeypatch, fake_snapshot_download)

    result = download(
        "qwen3-vl-8b",
        str(tmp_path),
        retries=1,
        retry_delay=0,
        max_workers=2,
        etag_timeout=42,
    )

    assert result == str(tmp_path / "ok")
    assert len(calls) == 2
    assert calls[0]["repo_id"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert calls[0]["repo_type"] == "model"
    assert calls[0]["local_dir"] == f"{tmp_path}/qwen3-vl-8b"
    assert calls[0]["max_workers"] == 2
    assert calls[0]["etag_timeout"] == 42


def test_download_does_not_retry_non_transient_error(tmp_path, monkeypatch):
    calls = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        raise ValueError("bad repo config")

    _install_fake_hf(monkeypatch, fake_snapshot_download)

    with pytest.raises(ValueError, match="bad repo config"):
        download("qwen3-vl-8b", str(tmp_path), retries=3, retry_delay=0)

    assert len(calls) == 1


def test_download_exhausts_retries_with_backoff(tmp_path, monkeypatch):
    calls = []
    sleeps = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        raise RemoteProtocolError("peer closed connection")

    _install_fake_hf(monkeypatch, fake_snapshot_download)

    with pytest.raises(RemoteProtocolError):
        download(
            "qwen3-vl-8b",
            str(tmp_path),
            retries=2,
            retry_delay=3,
            sleep_fn=sleeps.append,
        )

    assert len(calls) == 3
    assert sleeps == [3, 6]
