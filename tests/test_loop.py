"""One capped run of the whole loop and its command (hermetic: a fake model, no real sleep)."""

from __future__ import annotations

import json
import socket
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_crystallization import ModelCallFailed, agent, cli, run_loop

pytestmark = pytest.mark.unit

SECRET = "sk-secret-value"
WORDS = ("invoice", "refund", "payment")
SOURCE = """\
def answer(data):
    text = data["text"].lower()
    if "invoice" in text or "refund" in text or "payment" in text:
        return {"answer": "billing"}
    return {"answer": "support"}
"""
ALWAYS_SUPPORT = 'def answer(data):\n    return {"answer": "support"}\n'
STAGES = ["record", "scout", "candidate", "shadow", "promotion", "forced demotion"]


class FakeModel:
    def __init__(self, source=SOURCE, failing=(), changes_after=1000):
        self.source, self.failing, self.changes_after = source, failing, changes_after
        self.calls = 0

    def __call__(self, *, system, prompt):
        self.calls += 1
        if self.calls in self.failing:
            raise ModelCallFailed(1)
        if "def answer(data)" in prompt:
            return self.source
        if self.calls > self.changes_after:
            return '{"answer":"changed"}'
        given, _ = json.JSONDecoder().raw_decode(prompt.rpartition("Input: ")[2])
        billing = any(word in given["text"].lower() for word in WORDS)
        return json.dumps({"answer": "billing" if billing else "support"})


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    waited = []
    monkeypatch.setattr(agent, "_sleep", waited.append)
    return waited


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    """The current and the temporary folder, so that anything a run leaves behind is seen."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


@pytest.fixture
def sdk(monkeypatch):
    """A fake Anthropic SDK: `clients` counts the clients built, `model` answers the requests."""

    class APIStatusError(Exception):
        pass

    class APIConnectionError(Exception):
        pass

    fake = SimpleNamespace(clients=0, model=FakeModel())

    def create(*, system, messages, **_):
        try:
            text = fake.model(system=system, prompt=messages[0]["content"])
        except ModelCallFailed as exc:
            raise APIConnectionError(SECRET) from exc
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])

    def client(**_):
        fake.clients += 1
        return SimpleNamespace(messages=SimpleNamespace(create=create))

    module = SimpleNamespace(
        Anthropic=client, APIStatusError=APIStatusError, APIConnectionError=APIConnectionError
    )
    monkeypatch.setitem(sys.modules, "anthropic", module)
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    return fake


def _line(report: str, name: str) -> str:
    [line] = [line for line in report.splitlines() if line.startswith(f"{name}: ")]
    return line.removeprefix(f"{name}: ")


def test_the_sample_goes_through_every_stage(folder):
    model = FakeModel()
    result = run_loop(model, folder / "report.md", max_calls=41)

    assert (result.stopped, result.calls, model.calls) == (None, 41, 41)
    report = result.report
    assert (folder / "report.md").read_text(encoding="utf-8") == report
    assert [path.name for path in folder.iterdir()] == ["report.md"]
    assert _line(report, "Outcome") == "completed"
    assert "sample_inputs.json (12 inputs)" in _line(report, "Inputs")
    assert _line(report, "Model calls") == "41 made, limit 41"
    assert _line(report, "Writing calls") == "1, other model calls: 40"
    assert _line(report, "Stages completed") == ", ".join(STAGES)
    assert _line(report, "Stages not reached") == "none"
    for text in (
        "Verdict: accepted. Score: 20.0 ",
        "Candidate: registered.",
        "offline check passed (12 answered, 0 declined",
        '        return {"answer": "billing"}',
        "20 matches, 0 diffs, 0 misses",
        "shadowing -> serving at ",
        "FORCED: serving -> shadowing at ",
        "(canary_diff)",
    ):
        assert text in report


@pytest.mark.parametrize(("limit", "stages"), [(1, 0), (20, 2), (21, 3), (40, 3)])
def test_the_limit_stops_the_run_and_the_report_says_where(folder, limit, stages):
    model = FakeModel()
    result = run_loop(model, folder / "report.md", max_calls=limit)

    assert model.calls == result.calls == limit
    assert result.stopped == f"the limit of {limit} model calls was reached"
    report = (folder / "report.md").read_text(encoding="utf-8")
    assert _line(report, "Outcome") == f"stopped, {result.stopped}"
    assert _line(report, "Model calls") == f"{limit} made, limit {limit}"
    assert _line(report, "Stages completed") == (", ".join(STAGES[:stages]) or "none")
    assert _line(report, "Stages not reached") == ", ".join(STAGES[stages:])


def test_a_failed_call_is_retried_and_counted(folder, waits):
    model = FakeModel(failing=(3, 22, 30))
    result = run_loop(model, folder / "report.md", max_calls=60)
    assert (result.stopped, result.calls, model.calls) == (None, 44, 44)
    assert waits == [1.0] * 3
    assert _line(result.report, "Writing calls") == "2, other model calls: 42"


def test_a_retry_does_not_pass_the_limit(folder):
    model = FakeModel(failing=(2, 3, 4))
    result = run_loop(model, folder / "report.md", max_calls=3)
    assert result.calls == model.calls == 3
    assert "limit of 3" in result.stopped


def test_a_provider_error_is_reported_without_its_text(folder):
    def model(*, system, prompt):
        raise PermissionError(SECRET)

    result = run_loop(model, folder / "report.md", max_calls=60)
    assert (result.stopped, result.calls) == ("a model call failed (PermissionError)", 1)
    assert SECRET not in (folder / "report.md").read_text(encoding="utf-8")


def test_an_unusable_reply_ends_the_run_with_a_report(folder):
    result = run_loop(lambda **_: "not JSON", folder / "report.md", max_calls=60)
    assert result.calls == 2
    assert "did not have the expected form" in result.stopped
    assert (folder / "report.md").read_text(encoding="utf-8") == result.report


def test_an_interrupted_run_leaves_a_report(folder):
    def model(*, system, prompt):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_loop(model, folder / "report.md", max_calls=60)
    report = (folder / "report.md").read_text(encoding="utf-8")
    assert _line(report, "Outcome") == "stopped, the run was interrupted"
    assert _line(report, "Model calls") == "1 made, limit 60"


@pytest.mark.parametrize(
    ("settings", "reason", "calls"),
    [
        ({"changes_after": 12}, "determinism_below_threshold", 20),
        ({"source": ALWAYS_SUPPORT}, "failed_corpus_check", 21),
        ({"source": "import os\n"}, "refused_source", 21),
        ({"changes_after": 25}, "4 matches, 1 diffs", 26),
    ],
    ids=["scout", "wrong-candidate", "refused-candidate", "shadow-diff"],
)
def test_no_promotion_is_reported_without_the_evidence(folder, settings, reason, calls):
    result = run_loop(FakeModel(**settings), folder / "report.md", max_calls=60)
    assert reason in result.stopped
    assert result.calls == calls
    assert "## Promotion" not in result.report
    assert "## Forced demotion" not in result.report


@pytest.mark.parametrize(
    "content",
    [
        "",
        "not JSON",
        "[]",
        '{"inputs": ["a"]}',
        '{"task": "t", "inputs": []}',
        '{"task": "t", "inputs": [1]}',
        '{"task": "t", "inputs": [" "]}',
    ],
    ids=["empty", "not-json", "list", "no-task", "no-inputs", "number", "blank"],
)
def test_an_unusable_inputs_file_is_refused_before_any_call(folder, content):
    inputs = folder / "inputs.json"
    inputs.write_text(content, encoding="utf-8")
    model = FakeModel()
    with pytest.raises(ValueError, match="is not a usable inputs file") as caught:
        run_loop(model, folder / "report.md", max_calls=60, inputs_path=inputs)
    assert len(str(caught.value).splitlines()) == 1
    assert model.calls == 0
    assert not (folder / "report.md").exists()


def test_an_existing_report_is_kept(folder):
    (folder / "report.md").write_text("paid for", encoding="utf-8")
    model = FakeModel()
    with pytest.raises(FileExistsError):
        run_loop(model, folder / "report.md", max_calls=60)
    assert model.calls == 0
    assert (folder / "report.md").read_text(encoding="utf-8") == "paid for"


@pytest.mark.parametrize("credential", ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"])
def test_command_runs_the_loop_on_the_users_inputs(folder, sdk, monkeypatch, capsys, credential):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv(credential, SECRET)
    inputs = ["My invoice is wrong", "It crashes", "Where is my refund?", "No sound"]
    content = json.dumps({"task": "Answer exactly billing or support.", "inputs": inputs})
    (folder / "mine.json").write_text(content, encoding="utf-8")

    argv = ["loop", "mine.json", "--report", "mine.md", "--max-calls", "41", "--spend"]
    assert cli.main(argv) == 0

    out, err = capsys.readouterr()
    assert "spends your money" in out.splitlines()[0]
    assert "at most 41 model calls" in out.splitlines()[0]
    assert out.splitlines()[1:] == ["completed; 41 model calls; report: mine.md"]
    assert (sdk.clients, sdk.model.calls) == (1, 41)
    report = Path("mine.md").read_text(encoding="utf-8")
    assert _line(report, "Inputs") == "mine.json (4 inputs)"
    for stage in STAGES:
        assert f"## {stage.capitalize()}\n" in report
    assert SECRET not in out + err + report


def test_command_counts_every_request_of_the_sdk(folder, sdk, capsys):
    sdk.model = FakeModel(failing=(2, 3, 6, 7))
    assert cli.main(["loop", "--max-calls", "7", "--spend"]) == 1
    assert sdk.model.calls == 7
    assert "stopped, the limit of 7 model calls was reached" in capsys.readouterr().out
    assert Path("loop-report.md").exists()


def _assert_refused(folder: Path, sdk, capsys, argv: list[str], *reasons: str) -> None:
    """The command exits with 1 and one line, and has built, called and written nothing."""
    assert cli.main(argv) == 1
    out, err = capsys.readouterr()
    assert (out, len(err.splitlines())) == ("", 1)
    for reason in reasons:
        assert reason in err
    assert SECRET not in err
    assert (sdk.clients, sdk.model.calls) == (0, 0)
    assert list(folder.iterdir()) == []


def test_command_calls_nothing_without_spend(folder, sdk, capsys):
    _assert_refused(folder, sdk, capsys, ["loop"], "spends your money", "60 model calls", "--spend")


@pytest.mark.parametrize("limit", ["0", "-1", "2.5", "many", ""])
def test_command_refuses_an_unusable_limit(sdk, capsys, limit):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["loop", f"--max-calls={limit}", "--spend"])
    assert stopped.value.code == 2
    assert "must be a whole number of at least 1" in capsys.readouterr().err
    assert sdk.clients == 0


def test_help_shows_the_default_limit(capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["loop", "--help"])
    assert stopped.value.code == 0
    assert "(default: 60)" in " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize("missing", ["ANTHROPIC_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL"])
def test_command_names_a_missing_setting(folder, sdk, monkeypatch, capsys, missing):
    if missing != "ANTHROPIC_API_KEY":
        monkeypatch.setenv("AI_CRYSTALLIZATION_PROVIDER", "openai-compatible")
    monkeypatch.setenv("OPENAI_MODEL", "m")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://caller.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.delenv(missing)
    _assert_refused(folder, sdk, capsys, ["loop", "--spend"], missing)


def test_command_names_the_missing_extra(folder, sdk, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "anthropic", None)
    _assert_refused(folder, sdk, capsys, ["loop", "--spend"], "ai-crystallization[anthropic]")


def test_an_outbound_connection_fails_in_every_test():
    with pytest.raises(RuntimeError, match="socket.getaddrinfo"):
        socket.create_connection(("127.0.0.1", 9))
    with socket.socket() as plain, pytest.raises(RuntimeError, match="socket.connect"):
        plain.connect(("127.0.0.1", 9))
