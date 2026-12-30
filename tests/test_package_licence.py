"""The built packages carry the Apache-2.0 licence, the project metadata and only the allowed files.

They are built with the locked hatchling in a fresh interpreter, without build isolation, so
nothing is downloaded."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]

# SHA-256 of https://www.apache.org/licenses/LICENSE-2.0.txt
APACHE_2_0_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"

BUILD = (
    "import sys; from hatchling.build import build_sdist, build_wheel; "
    "build_wheel(sys.argv[1]); build_sdist(sys.argv[1])"
)

SUMMARY = (
    "Turn a repeated LLM call into plain Python code once it has earned it: "
    "record, compare in shadow, then serve with a canary"
)
KEYWORDS = {
    "llm",
    "crystallization",
    "deterministic",
    "shadow-testing",
    "canary",
    "code-generation",
    "decorator",
    "pydantic",
    "anthropic",
    "openai-compatible",
}
CLASSIFIERS = {
    "Development Status :: 3 - Alpha",
    "Intended Audience :: Developers",
    "Operating System :: OS Independent",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3 :: Only",
    "Programming Language :: Python :: 3.12",
    "Programming Language :: Python :: 3.13",
    "Programming Language :: Python :: 3.14",
    "Programming Language :: Python :: 3.15",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
    "Topic :: Software Development :: Libraries :: Python Modules",
}
LINKS = {
    "Homepage, https://github.com/pyultrasync/ai-crystallization",
    "Source, https://github.com/pyultrasync/ai-crystallization",
    "Issues, https://github.com/pyultrasync/ai-crystallization/issues",
    "Changelog, https://github.com/pyultrasync/ai-crystallization/blob/main/CHANGELOG.md",
}

SDIST_FOLDERS = ("src/", "tests/")
SDIST_FILES = {
    "README.md",
    "LICENSE",
    "CHANGELOG.md",
    "pyproject.toml",
    "uv.lock",
    ".github/workflows/ci.yml",
    ".claude/skills/ai-crystallization/SKILL.md",
}
ADDED_BY_HATCHLING = {"PKG-INFO", ".gitignore"}


def test_the_licence_file_is_the_unmodified_apache_text():
    assert hashlib.sha256((ROOT / "LICENSE").read_bytes()).hexdigest() == APACHE_2_0_SHA256


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder with the wheel and the source distribution."""
    out = tmp_path_factory.mktemp("dist")
    done = subprocess.run(
        [sys.executable, "-c", BUILD, str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return out


def _sdist_files(built: Path) -> dict[str, bytes]:
    """Path below the top folder -> content, for every member of the source distribution."""
    [sdist] = built.glob("*.tar.gz")
    files = {}
    with tarfile.open(sdist) as archive:
        for member in archive.getmembers():
            content = archive.extractfile(member)
            assert content is not None, member.name
            files[member.name.partition("/")[2]] = content.read()
    return files


def test_the_built_wheel_names_and_contains_the_licence(built):
    [wheel] = built.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        [metadata_name] = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        metadata = BytesParser().parsebytes(archive.read(metadata_name))
        assert metadata["License-Expression"] == "Apache-2.0"
        assert metadata.get_all("License-File") == ["LICENSE"]
        assert (metadata["Summary"] or "").strip()
        dist_info = metadata_name.removesuffix("METADATA")
        packed = archive.read(f"{dist_info}licenses/LICENSE")
        assert "ai_crystallization/sample_inputs.json" in archive.namelist()
    assert packed == (ROOT / "LICENSE").read_bytes()


def test_both_packages_carry_the_project_metadata(built):
    [wheel] = built.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        [name] = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        raw = archive.read(name)
    assert _sdist_files(built)["PKG-INFO"] == raw
    metadata = BytesParser().parsebytes(raw)
    assert metadata["Summary"] == SUMMARY
    assert metadata["Author"] == "pyultrasync"
    assert set(metadata["Keywords"].split(",")) == KEYWORDS
    assert set(metadata.get_all("Classifier", [])) == CLASSIFIERS
    assert set(metadata.get_all("Project-URL", [])) == LINKS
    assert metadata["Description-Content-Type"] == "text/markdown"
    assert metadata.get_payload(decode=True) == (ROOT / "README.md").read_bytes()


def test_every_stated_version_is_the_released_one(built):
    def read(path: str) -> str:
        return (ROOT / path).read_text(encoding="utf-8")

    skill = ".claude/skills/ai-crystallization"
    [wheel] = built.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        [name] = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        wheel_metadata = BytesParser().parsebytes(archive.read(name))
    sdist_metadata = BytesParser().parsebytes(_sdist_files(built)["PKG-INFO"])
    stated = {
        "pyproject.toml": [tomllib.loads(read("pyproject.toml"))["project"]["version"]],
        "uv.lock": [
            package["version"]
            for package in tomllib.loads(read("uv.lock"))["package"]
            if package["name"] == "ai-crystallization"
        ],
        "plugin.json": [json.loads(read(f"{skill}/.claude-plugin/plugin.json"))["version"]],
        "docs/guide.md": re.findall(
            r"^Version (\d+\.\d+\.\d+)\. The library is young", read("docs/guide.md"), flags=re.M
        ),
        "SKILL.md": re.findall(
            r"^- Version (\d+\.\d+\.\d+)\. The API", read(f"{skill}/SKILL.md"), flags=re.M
        ),
        "CHANGELOG.md": re.findall(r"^## (\d.+)$", read("CHANGELOG.md"), flags=re.M),
        "wheel": [wheel_metadata["Version"]],
        "sdist": [sdist_metadata["Version"]],
    }
    assert stated == {place: ["0.3.0"] for place in stated}


def test_the_source_distribution_holds_only_the_allowed_files(built):
    names = set(_sdist_files(built))
    outside = {name for name in names if not name.startswith(SDIST_FOLDERS)}
    assert outside == SDIST_FILES | ADDED_BY_HATCHLING
    assert {"src/ai_crystallization/__init__.py", "tests/test_package_licence.py"} <= names
    assert not [name for name in names if name.startswith("evidence/")]
