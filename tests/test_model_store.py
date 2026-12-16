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


def test_ct2_manifest_does_not_relax_hf_pickle_guard(tmp_path):
    import json
    from server.asr_cpu import FORMAT, REQUIRED, SOURCE_REVISION, digest, verify_ct2
    from server.app import verify_model_manifest
    names=REQUIRED | {"vocabulary.json"}
    for name in names:
        (tmp_path/name).write_bytes(b"fixture")
    source="a"*64
    meta={"format":FORMAT,"source_revision":SOURCE_REVISION,
          "source_manifest_sha256":source,"quantization":"int8",
          "files":{name:digest(tmp_path/name) for name in names}}
    m=tmp_path/"manifest.json"
    m.write_text(json.dumps(meta))
    sha=digest(m)
    assert verify_ct2(tmp_path,sha,source)==meta
    with pytest.raises(ValueError):
        verify_ct2(tmp_path,sha,"b"*64)
    with pytest.raises(ValueError):
        verify_model_manifest(tmp_path,sha,kind="asr")
    (tmp_path/"model.bin").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        verify_ct2(tmp_path,sha,source)
    (tmp_path/"model.bin").write_bytes(b"fixture")
    (tmp_path/"unsafe.pkl").write_bytes(b"bad")
    with pytest.raises(ValueError):
        verify_ct2(tmp_path,sha,source)
