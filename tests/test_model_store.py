import hashlib
import io
import time
import pytest
from server.install_asr import FILES, metadata, copy_verified


def test_pinned_source_tree():
    rows = [{"type": "file", "path": n, "size": 3,
             **({"lfs": {"oid": "a"*64, "size": 3}} if n == "model.safetensors"
                else {"oid": "b"*40})} for n in FILES]
    rows.append({"type": "file", "path": "pytorch_model.bin", "size": 999})
    specs = metadata(rows)
    assert set(specs) == FILES
    assert specs["model.safetensors"] == (3, "sha256", "a"*64)
    with pytest.raises(ValueError):
        metadata(rows[1:] if rows[0]["path"] in FILES else [])
    with pytest.raises(ValueError):
        metadata(rows + [rows[0]])
    bad = [dict(x) for x in rows]
    next(x for x in bad if x["path"] == "model.safetensors")["lfs"] = {"oid": "bad", "size": 3}
    with pytest.raises(ValueError):
        metadata(bad)


def test_copy_checks_both_digest_types(tmp_path):
    data = b"abc"
    sha = hashlib.sha256(data).hexdigest()
    git = hashlib.sha1(b"blob 3\0abc", usedforsecurity=False).hexdigest()
    for i, spec in enumerate([(3, "sha256", sha), (3, "git-sha1", git)]):
        p = tmp_path / str(i)
        assert copy_verified(io.BytesIO(data), p, spec, time.monotonic()+2) == sha
        assert p.read_bytes() == data


@pytest.mark.parametrize("data,spec", [
    (b"abcd", (3, "sha256", "a"*64)),
    (b"ab", (3, "sha256", "a"*64)),
    (b"abc", (3, "sha256", "a"*64)),
])
def test_bad_stream_rejected(tmp_path, data, spec):
    with pytest.raises(ValueError):
        copy_verified(io.BytesIO(data), tmp_path/"bad", spec, time.monotonic()+2)


def test_asr_explicit_local_loader(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace
    import server.app as app
    calls = {}
    model = SimpleNamespace()
    model.eval = lambda: model
    processor = SimpleNamespace(tokenizer=object(), feature_extractor=object())
    def fake_model(path, **kw):
        calls["model"] = (path, kw)
        return model
    def fake_processor(path, **kw):
        calls["processor"] = (path, kw)
        return processor
    def fake_pipeline(task, **kw):
        calls["pipeline"] = (task, kw)
        return "recognizer"
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForSpeechSeq2Seq=SimpleNamespace(from_pretrained=fake_model),
        AutoProcessor=SimpleNamespace(from_pretrained=fake_processor),
        pipeline=fake_pipeline,
    ))
    monkeypatch.setattr(app, "verify_model_manifest", lambda *args, **kw: calls.update(verified=(args, kw)))
    assert app.load_asr_recognizer(tmp_path, "digest", SimpleNamespace(type="cpu")) == "recognizer"
    assert calls["verified"][1]["kind"] == "asr"
    assert calls["model"][1] == dict(local_files_only=True, trust_remote_code=False, use_safetensors=True)
    assert calls["processor"][1] == dict(local_files_only=True, trust_remote_code=False)
    assert calls["pipeline"][1]["model"] is model
    assert calls["pipeline"][1]["tokenizer"] is processor.tokenizer
    assert calls["pipeline"][1]["feature_extractor"] is processor.feature_extractor
    assert calls["pipeline"][1]["device"] == -1
    assert "model_kwargs" not in calls["pipeline"][1]
