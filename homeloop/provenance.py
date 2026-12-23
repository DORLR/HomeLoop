import platform
import subprocess
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from homeloop import config


def capture(records):
    root = config.CONFIGS.parent

    def git(*args):
        result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    versions = {}
    for package in ("pydantic", "numpy", "pillow", "ruamel.yaml", "httpx", "isaacsim", "imageio"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    sources = [root / "assets.lock"]
    for directory in ("homeloop", "configs", "scripts"):
        sources.extend(path for path in (root / directory).rglob("*")
                       if path.is_file() and path.suffix in (".py", ".yaml", ".md", ".txt", ".sh")
                       and "__pycache__" not in path.parts)
    hashes = {}
    with ZipFile(records.directory / "source.zip", "w", ZIP_DEFLATED) as archive:
        for path in sorted(sources):
            if path.exists():
                data = path.read_bytes()
                name = str(path.relative_to(root))
                entry = ZipInfo(name)
                entry.compress_type = ZIP_DEFLATED
                archive.writestr(entry, data)
                hashes[name] = sha256(data).hexdigest()
    records.write("source.json", hashes)
    return {"revision": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
            "python": platform.python_version(), "platform": platform.platform(), "packages": versions,
            "source_sha256": sha256((records.directory / "source.json").read_bytes()).hexdigest()}
