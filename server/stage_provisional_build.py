"""Build the minimal private upload context from a pinned Git commit and exact weights."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tarfile

from server.provisional_pins import OOD_SHA, PROFILE, SENTIMENT_MANIFEST, SENTIMENT_VERSION
from server.provisional_public_boot import PUBLIC_COMPAT_MARKER, PUBLIC_SENTINEL


STAGE_COMPAT_RELATIVE_PATH = "server/demo_verified_launcher.py"
STAGE_COMPAT_SOURCE = (
    '"""Stage-context-only wrapper for the existing verified demo start command."""\n'
    'from server.provisional_app import serve_app\n'
    'from server.provisional_stage import create_staging_app\n\n'
    'if __name__ == "__main__":\n'
    '    serve_app(create_staging_app())\n'
)


def stage_compat_source(profile):
    if profile == "public":
        return None
    if profile == "staging":
        return STAGE_COMPAT_SOURCE
    raise ValueError("Unknown upload context profile")


def public_app_source(source):
    """Replace exactly the final standard boot binding only in the private upload."""
    anchor = "\napp=create_app()"
    if source.rstrip().count(anchor) != 1 or not source.rstrip().endswith(anchor):
        raise ValueError("Unexpected standard ASGI binding; refusing to package")
    return source.rstrip()[:-len(anchor)] + (
        "\nfrom server.provisional_public_boot import create_public_upload_app as _private_upload_app\n"
        "app = _private_upload_app()\n"
    )


def digest(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("Artifact must be a regular file")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_bundle(bundle):
    bundle = Path(bundle)
    sentiment = bundle / "sentiment"
    if (bundle.is_symlink() or sentiment.is_symlink()
            or {p.name for p in bundle.iterdir()} != {"ood-char-c8.json", "sentiment"}):
        raise ValueError("Unexpected provisional bundle structure")
    ood = bundle / "ood-char-c8.json"
    manifest = sentiment / "manifest.json"
    if digest(ood) != OOD_SHA or digest(manifest) != SENTIMENT_MANIFEST:
        raise ValueError("Pinned artifact digest mismatch")
    meta = json.loads(manifest.read_text())
    if meta["model_version"] != SENTIMENT_VERSION:
        raise ValueError("Pinned sentiment version mismatch")
    files = meta["files"]
    if {p.name for p in sentiment.iterdir()} != set(files) | {"manifest.json"}:
        raise ValueError("Unexpected sentiment files")
    items = {"ood-char-c8.json": OOD_SHA, "sentiment/manifest.json": SENTIMENT_MANIFEST}
    items.update({"sentiment/" + name: checksum for name, checksum in files.items()})
    for name, checksum in items.items():
        if digest(bundle / name) != checksum:
            raise ValueError("Pinned bundle file checksum mismatch")
    return items


def verify_commit(repo, revision):
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Pass a full commit SHA")
    resolved = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--verify", revision + "^{commit}"],
        text=True,
    ).strip()
    if revision != resolved:
        raise ValueError("Unexpected Git revision")
    return subprocess.check_output(
        ["git", "-C", str(repo), "archive", "--format=tar", revision, "server", "src"]
    )


def stage(repo, revision, bundle, destination, profile="public"):
    launcher = stage_compat_source(profile)
    items = verify_bundle(bundle)
    code = verify_commit(repo, revision)
    destination = Path(destination)
    destination.mkdir(mode=0o700, exist_ok=False)
    try:
        # git archive includes no .git content, local files, environments or auth.
        with tarfile.open(fileobj=io.BytesIO(code), mode="r:") as archive:
            members = archive.getmembers()
            if any(not (m.isfile() or m.isdir()) for m in members):
                raise ValueError("Unexpected non-file in Git source")
            archive.extractall(destination, members=members, filter="data")
        compat_path = destination / STAGE_COMPAT_RELATIVE_PATH
        if compat_path.exists() or compat_path.is_symlink():
            raise ValueError("Archive contains stale demo launcher")
        if launcher is not None:
            with compat_path.open("x", encoding="utf-8") as handle:
                handle.write(launcher)
        marker = destination / "server" / PUBLIC_SENTINEL
        if marker.exists() or marker.is_symlink():
            raise ValueError("Archive contains stale public-upload marker")
        if profile == "public":
            app_file = destination / "server" / "app.py"
            app_file.write_text(public_app_source(app_file.read_text(encoding="utf-8")), encoding="utf-8")
            with marker.open("x", encoding="utf-8") as handle:
                handle.write(PUBLIC_COMPAT_MARKER + "\n")
        dockername = "Dockerfile.technical-stage" if profile == "staging" else "Dockerfile.provisional"
        dockerfile = destination / "server" / dockername
        shutil.copyfile(dockerfile, destination / "Dockerfile")
        # Both currently verified dashboard/default paths use identical image content.
        shutil.copyfile(dockerfile, destination / "server" / "Dockerfile")
        if profile == "staging":
            (destination / "railway.toml").write_text(
                '[build]\n'
                'dockerfilePath = "Dockerfile"\n'
                '[deploy]\n'
                'startCommand = "python -m server.provisional_stage"\n'
                'healthcheckPath = "/health"\n'
                'healthcheckTimeout = 120\n',
                encoding="utf-8",
            )
        private = destination / "private-provisional-models" / PROFILE
        (private / "sentiment").mkdir(mode=0o700, parents=True)
        for name in items:
            shutil.copyfile(Path(bundle) / name, private / name)
        if verify_bundle(private) != items:
            raise ValueError("Uploaded build context differs from verified input")
    except Exception:
        shutil.rmtree(destination)
        raise
    print(f"PRIVATE_BUILD_CONTEXT_VERIFIED commit={revision} artifacts={len(items)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("repo", "revision", "bundle", "destination"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--profile", choices=("public", "staging"), default="public")
    stage(**vars(parser.parse_args()))
