"""The CI workflow runs the suite on every supported Python behind one check named `test`.

No YAML parser is installed, so this reads the plain two-space layout the workflow uses.
"""

from __future__ import annotations

import pathlib
import re
import tomllib

import pytest

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"

# Newest stable CPython 3.x minor. requires-python has no upper bound, so raise this, and add the
# version to the workflow, when a new minor is released.
NEWEST_STABLE_MINOR = 15

TEST_JOB = """\
    name: test
    needs: [static, suite]
    if: always()
    runs-on: ubuntu-latest
    steps:
      - env:
          STATIC: ${{ needs.static.result }}
          SUITE: ${{ needs.suite.result }}
        run: |
          echo "static: $STATIC, suite: $SUITE"
          [ "$STATIC" = success ] && [ "$SUITE" = success ]
""".splitlines()


def _jobs(path: pathlib.Path) -> dict[str, list[str]]:
    """Job id -> the lines of that job, without blank and comment lines."""
    lines = path.read_text(encoding="utf-8").splitlines()
    jobs: dict[str, list[str]] = {}
    current = ""
    for line in lines[lines.index("jobs:") + 1 :]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith("  "):
            break
        if line[2] != " ":
            current = line.partition(":")[0].strip().strip("'\"")
            assert current not in jobs, f"{path.name}: job {current} is defined twice"
            jobs[current] = []
        else:
            jobs[current].append(line)
    return jobs


def _check_name(job_id: str, lines: list[str]) -> str:
    """The name GitHub reports for a job: its `name`, or its id when it has none."""
    for line in lines:
        if line.startswith("    name:"):
            return line.partition(":")[2].partition(" #")[0].strip().strip("'\"")
    return job_id


def _supported_versions() -> list[str]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    prefix, _, lowest = project["requires-python"].partition("3.")
    assert prefix == ">=" and lowest.isdecimal(), "requires-python changed form: update this test"
    return [f"3.{minor}" for minor in range(int(lowest), NEWEST_STABLE_MINOR + 1)]


def test_suite_runs_on_every_supported_version():
    suite = _jobs(WORKFLOWS / "ci.yml")["suite"]
    versions = ", ".join(f'"{version}"' for version in _supported_versions())
    start = suite.index("    strategy:")
    # The next key follows directly, so nothing can include or exclude versions.
    assert suite[start : start + 5] == [
        "    strategy:",
        "      fail-fast: false",
        "      matrix:",
        f"        python-version: [{versions}]",
        "    runs-on: ubuntu-latest",
    ]
    assert "    name: suite (py${{ matrix.python-version }})" in suite
    assert "      - run: uv sync --frozen --python ${{ matrix.python-version }}" in suite
    assert "      - run: uv run pytest -q" in suite


def test_exactly_one_job_reports_the_check_named_test():
    paths = sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])
    reporting = [
        (path.name, job_id)
        for path in paths
        for job_id, lines in _jobs(path).items()
        if _check_name(job_id, lines) == "test"
    ]
    assert reporting == [("ci.yml", "test")]


def test_the_test_job_always_runs_and_requires_every_other_job():
    jobs = _jobs(WORKFLOWS / "ci.yml")
    assert sorted(jobs) == ["static", "suite", "test"]
    assert jobs["test"] == TEST_JOB
    # A job allowed to fail would still report `success` to the job that needs it.
    assert "continue-on-error" not in (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")


def test_static_checks_still_run():
    static = _jobs(WORKFLOWS / "ci.yml")["static"]
    for command in ("ruff check .", "ruff format --check .", "mypy src"):
        assert f"      - run: uv run {command}" in static


def _block(lines: list[str], key: str) -> list[str]:
    """A job's `key` line and the lines nested under it, or nothing when it has no such key."""
    found: list[str] = []
    for line in lines:
        if found and not line.startswith("     "):
            break
        if found or line.startswith(f"    {key}:"):
            found.append(line)
    return found


def test_publish_starts_only_from_a_pushed_version_tag():
    lines = (WORKFLOWS / "publish.yml").read_text(encoding="utf-8").splitlines()
    top = [line for line in lines if line.strip() and not line.lstrip().startswith("#")]
    jobs = top.index("jobs:")
    # Everything outside the jobs, so no other trigger and no workflow-level permission fits in.
    assert top[:jobs] == [
        "name: publish",
        "on:",
        "  push:",
        '    tags: ["v*.*.*"]',
        "permissions: {}",
    ]
    assert all(line.startswith("  ") for line in top[jobs + 1 :])


def test_only_the_upload_job_in_the_pypi_environment_gets_a_publishing_identity():
    jobs = _jobs(WORKFLOWS / "publish.yml")
    # With no workflow-level permission, a job can request only what its own block names.
    assert {job_id: _block(lines, "permissions") for job_id, lines in jobs.items()} == {
        "build": ["    permissions:", "      contents: read"],
        "publish": ["    permissions:", "      id-token: write"],
    }
    uploading = [job_id for job_id in jobs if "gh-action-pypi-publish@" in "".join(jobs[job_id])]
    assert uploading == ["publish"]
    assert _block(jobs["publish"], "environment")[:2] == ["    environment:", "      name: pypi"]
    for path in WORKFLOWS.iterdir():
        text = path.read_text(encoding="utf-8")
        assert path.name == "publish.yml" or not re.search("id-token|write-all", text), path.name
