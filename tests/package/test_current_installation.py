"""Version-independent documented build checks need only the standard library."""
import importlib.util
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("current_installation", ROOT / "scripts/check_current_installation.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def wheel(path, *, version=None, name="spectra", source=True, extra_metadata=False):
    if version is None: version = module.__version__
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("spectra.dist-info/METADATA", f"Name: {name}\nVersion: {version}\n")
        if source:
            for member in sorted(module.REQUIRED_SOURCES):
                archive.writestr(member, "fixture")
        if extra_metadata: archive.writestr("other.dist-info/METADATA", "Name: other\nVersion: 1\n")


def test_selects_current_wheel_without_version_in_command(tmp_path):
    p = tmp_path / f"spectra-{module.__version__}-py3-none-any.whl"; wheel(p)
    assert module.select_wheel(tmp_path) == p


@pytest.mark.parametrize("kind", ["empty", "ambiguous", "stale", "wrong_project", "missing_source", "ambiguous_metadata"])
def test_refuses_ambiguous_or_stale_build(kind, tmp_path):
    if kind != "empty":
        wheel(tmp_path / f"spectra-{module.__version__}-py3-none-any.whl", version="0.0.0" if kind == "stale" else None,
              name="other" if kind == "wrong_project" else "spectra",
              source=kind != "missing_source", extra_metadata=kind == "ambiguous_metadata")
    if kind == "ambiguous": wheel(tmp_path / "two.whl")
    with pytest.raises(ValueError): module.select_wheel(tmp_path)


@pytest.mark.parametrize("change", [
    None, "research_test", "private_doc", "unlisted_example", "wildcard_docs", "model",
    "changed", "missing_source", "missing_guide", "duplicate", "symlink", "hardlink", "escape", "backslash",
    "wrong_root", "metadata", "missing_metadata", "oversized_metadata",
])
def test_source_archive_has_only_selected_matching_files(tmp_path, change):
    source = tmp_path / "source"
    files = {f"{name}/__init__.py": b'"""Synthetic package."""\n'
             for name in module.SOURCE_PACKAGES}
    files.update({
        "MANIFEST.in": (b"include README.md docs/API.md assets/readme/chart-data.json\n"
                        b"include examples/tiny.cnf\n"),
        "pyproject.toml": b'[project]\nname = "spectra"\nversion = "1.2.3"\n',
        "README.md": b"# Fixture\n", "docs/API.md": b"# Public guide\n",
        "assets/readme/chart-data.json": b"{}\n", "examples/tiny.cnf": b"p cnf 0 0\n",
    })
    for name, raw in files.items():
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    unselected = {"docs/internal.md": b"# Local fixture\n"}
    if change in (None, "unlisted_example"):
        unselected["examples/extra.cnf"] = b"p cnf 0 0\n"
    for name, raw in unselected.items():
        (source / name).write_bytes(raw)
    expected_count = len(files)
    files["PKG-INFO"] = b"Metadata-Version: 2.4\nName: spectra\nVersion: 1.2.3\n"
    extra = {"research_test": "tests/test_probe.py", "private_doc": "docs/internal.md",
             "unlisted_example": "examples/extra.cnf", "model": "spectra/weights.pt",
             "escape": "../escape", "backslash": "dir\\file"}
    if change in extra:
        name = extra[change]
        files[name] = unselected.get(name, b"synthetic fixture")
    elif change == "wildcard_docs":
        files["MANIFEST.in"] = files["MANIFEST.in"].replace(b"docs/API.md", b"docs/*.md")
        (source / "MANIFEST.in").write_bytes(files["MANIFEST.in"])
        files["docs/internal.md"] = unselected["docs/internal.md"]
    elif change == "changed":
        files["spectra/__init__.py"] = b"changed bytes\n"
    elif change == "missing_source":
        files.pop("spectra/__init__.py")
    elif change == "missing_guide":
        files.pop("docs/API.md")
    elif change == "metadata":
        files["PKG-INFO"] = b"Name: other\nVersion: 1.2.3\n"
    elif change == "missing_metadata":
        files.pop("PKG-INFO")
    elif change == "oversized_metadata":
        files["spectra.egg-info/entry_points.txt"] = b"x" * (1024 * 1024 + 1)
    path = tmp_path / "spectra-1.2.3.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        prefix = "other" if change == "wrong_root" else "spectra-1.2.3"
        for name, raw in files.items():
            entry = tarfile.TarInfo(f"{prefix}/{name}")
            entry.size = len(raw)
            archive.addfile(entry, io.BytesIO(raw))
        if change == "duplicate":
            entry = tarfile.TarInfo(f"{prefix}/docs/API.md")
            archive.addfile(entry, io.BytesIO())
        elif change in ("symlink", "hardlink"):
            entry = tarfile.TarInfo(f"{prefix}/link")
            entry.type = tarfile.SYMTYPE if change == "symlink" else tarfile.LNKTYPE
            entry.linkname = "docs/API.md"
            archive.addfile(entry)
    if change:
        with pytest.raises(ValueError):
            module.verify_sdist(path, source, "1.2.3")
    else:
        assert module.verify_sdist(path, source, "1.2.3") == {
            "matched_sdist_files": expected_count, "sdist_identity": "PASS"}

def test_build_drops_unlisted_files_from_cached_sources(tmp_path):
    pytest.importorskip("setuptools", minversion="77.0.3")
    source = tmp_path / "source"
    source.mkdir()
    for name in ("MANIFEST.in", "pyproject.toml", "LICENSE", "README.md"):
        shutil.copyfile(ROOT / name, source / name)
    public = ("spectra/__init__.py", "docs/cli.md", "examples/tiny.cnf")
    private = ("docs/draft.md", "examples/draft.cnf", "local/run.json", "notes.txt")
    for name in public + private:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    cache = source / "spectra.egg-info" / "SOURCES.txt"
    cache.parent.mkdir()
    cache.write_text("\n".join(private) + "\n", encoding="utf-8")
    dist = tmp_path / "dist"
    dist.mkdir()
    build = "import sys; from setuptools.build_meta import build_sdist; build_sdist(sys.argv[1])"
    subprocess.run([sys.executable, "-B", "-c", build, str(dist)], cwd=source,
                   capture_output=True, text=True, check=True, timeout=60)
    archive, = dist.glob("*.tar.gz")
    with tarfile.open(archive) as tar:
        files = {entry.name.split("/", 1)[1] for entry in tar if entry.isfile()}
    assert set(public) <= files
    assert files.isdisjoint(private)
