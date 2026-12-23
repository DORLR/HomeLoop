"""Make the asset trees match the revision assets.lock pins, fetching what is missing and deleting what is not in it."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.hf_api import RepoFile

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "assets.lock"
TREES = ("assets",)
BLOCK = 1 << 20
# Non-redistributable NVIDIA assets populated locally by scripts/fetch_nvidia_assets.py
LOCAL_NVIDIA = (
    "assets/fetched/Assets/",
    "assets/fetched/Materials/",
    "assets/materials/Architecture/",
    "assets/materials/Carpet/",
    "assets/materials/Masonry/",
    "assets/materials/Natural/",
    "assets/materials/Stone/",
    "assets/materials/Wood/",
    "assets/people/body.usda",
    "assets/people/clips/",
    "assets/people/poses/",
    "assets/people/textures/",
    "assets/robots/spot/spot_with_arm.usd",
    "assets/robots/spot/configuration/",
    "assets/robots/spot/materials/",
)


def pinned():
    fields = dict(line.split(":", 1) for line in LOCK.read_text().splitlines() if line.strip())
    return fields["repo"].strip(), fields["revision"].strip()


def digest(path):
    hashed = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK), b""):
            hashed.update(block)
    return hashed.hexdigest()


def pins(repo, revision, prefixes):
    entries = HfApi().list_repo_tree(repo, revision=revision, repo_type="dataset", recursive=True)
    return {entry.path: entry.lfs.sha256 for entry in entries
            if isinstance(entry, RepoFile) and entry.path.startswith(prefixes)}


def present(prefixes):
    return [rel for prefix in prefixes if (ROOT / prefix).is_dir()
            for path in sorted((ROOT / prefix).rglob("*")) if path.is_file()
            for rel in [str(path.relative_to(ROOT))] if not rel.startswith(LOCAL_NVIDIA)]


def prune(prefixes):
    for prefix in prefixes:
        for path in sorted((ROOT / prefix).rglob("*"), key=lambda path: -len(path.parts)):
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", default=list(TREES), metavar="PREFIX")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    repo, revision = pinned()
    prefixes = tuple(args.only)
    wanted = pins(repo, revision, prefixes)
    with ThreadPoolExecutor() as pool:
        matches = pool.map(lambda path: (ROOT / path).is_file() and digest(ROOT / path) == wanted[path], wanted)
        stale = [path for path, same in zip(wanted, matches) if not same]
    extra = [path for path in present(prefixes) if path not in wanted]
    if args.check:
        for path in stale:
            print(f"missing or changed: {path}")
        for path in extra:
            print(f"not in the pinned revision: {path}")
        raise SystemExit(1 if stale or extra else 0)
    if stale:
        snapshot_download(repo, revision=revision, repo_type="dataset", local_dir=ROOT, allow_patterns=stale)
    for path in extra:
        (ROOT / path).unlink()
    prune(prefixes)
    wrong = [path for path in stale if digest(ROOT / path) != wanted[path]]
    if wrong:
        raise SystemExit(f"{len(wrong)} files do not match the pinned revision, first {wrong[0]}")
    print(f"{len(wanted)} files at {revision[:12]}: {len(stale)} fetched, {len(extra)} deleted")


if __name__ == "__main__":
    main()
