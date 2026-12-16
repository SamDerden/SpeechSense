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
