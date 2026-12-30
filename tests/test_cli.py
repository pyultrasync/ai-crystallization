"""`route_status()` and the installed command read a store without writing to it (hermetic)."""

from __future__ import annotations

import pkgutil
import re
import sqlite3
import sys
import tomllib
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

import ai_crystallization
from ai_crystallization import (
    CorpusRecorder,
    CrystalRegistry,
    RouteStatus,
    Stage,
    StageCause,
    StageChange,
    UnknownStage,
    cli,
    crystallization_report,
    crystallize,
    render_report,
    route_status,
)
from ai_crystallization.__main__ import main as generate_main
from ai_crystallization.lifecycle import demote_persisted
from ai_crystallization.shadow import ShadowRow, append_row
from ai_crystallization.state import StateStore, StoredCandidate

pytestmark = pytest.mark.unit

COMMANDS = ("status", "scout", "report")
ACTIONS = ("build", "promote", "demote", "retire")
REPO = Path(__file__).resolve().parents[1]


def _refuse(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("a read must not use the network or a model")


def _files(folder: Path) -> dict[str, bytes]:
    """Relative path -> content of every entry under `folder`; a folder has no content."""
    return {
        str(path.relative_to(folder)): b"" if path.is_dir() else path.read_bytes()
        for path in folder.rglob("*")
    }


@pytest.fixture
def announced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[StageChange]:
    """A store with `triage` in shadowing and `once` called one time; its announced changes."""
    changes: list[StageChange] = []
    crystals = CrystalRegistry()

    @crystallize(crystals=crystals, root=tmp_path, name="triage", on_stage_change=changes.append)
    def triage(ticket: str) -> str:
        return ticket.upper()

    @crystallize(crystals=crystals, root=tmp_path, name="once", on_stage_change=changes.append)
    def once(ticket: str) -> str:
        return ticket

    for _ in range(10):
        triage("a")
        triage("b")
    once("a")
    monkeypatch.setattr("socket.socket", _refuse)
    monkeypatch.setattr("ai_crystallization.agent.configured_model", _refuse)
    return changes


def _output(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    """What a successful command prints."""
    assert cli.main(argv) == 0
    out, err = capsys.readouterr()
    assert err == ""
    return out


def test_route_status_gives_the_stage_and_whole_history_of_each_route(tmp_path, announced):
    store = tmp_path / "state.db"
    before = _files(tmp_path)

    once, triage = route_status(state_path=store)

    assert (once.route_key, once.stage, once.history) == ("once", Stage.RECORDED, ())
    assert (triage.route_key, triage.stage) == ("triage", Stage.SHADOWING)
    assert triage.history == tuple(announced)
    assert [change.to_stage for change in triage.history] == ["scouted", "built", "shadowing"]
    assert route_status(state_path=store, route_key="triage") == [triage]
    assert _files(tmp_path) == before
    assert {"RouteStatus", "route_status"} <= set(ai_crystallization.__all__)


def test_route_status_refuses_a_missing_store_and_an_unknown_route(tmp_path, announced):
    before = _files(tmp_path)

    with pytest.raises(FileNotFoundError, match="no store at"):
        route_status(state_path=tmp_path / "missing" / "state.db")
    with pytest.raises(LookupError, match="no route 'nope'"):
        route_status(state_path=tmp_path / "state.db", route_key="nope")

    assert _files(tmp_path) == before


def test_the_installed_command_is_main_and_its_help_lists_every_command(capsys):
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert pkgutil.resolve_name(project["scripts"]["ai-crystallization"]) is cli.main

    with pytest.raises(SystemExit) as stopped:
        cli.main(["--help"])

    assert stopped.value.code == 0
    listed = re.findall(r"^ +(\w+)  ", capsys.readouterr().out, flags=re.MULTILINE)
    assert listed == [*COMMANDS, *ACTIONS, "loop"]


@pytest.mark.parametrize("argv", [["--help"], ["report", "--help"]])
def test_the_help_of_report_says_who_answered_and_claims_no_saving(capsys, argv):
    with pytest.raises(SystemExit) as stopped:
        cli.main(argv)

    assert stopped.value.code == 0
    text = " ".join(capsys.readouterr().out.split())  # the help wraps at the terminal width
    assert "who answered each route's calls" in text
    assert "sav" not in text  # neither "what that saved" nor any other saving claim


@pytest.mark.parametrize("main", [cli.main, generate_main])
def test_the_help_says_that_a_function_and_the_table_serve_side_by_side(capsys, main):
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])

    assert stopped.value.code == 0
    text = " ".join(capsys.readouterr().out.split())  # the help wraps at the terminal width
    assert "the table of recorded answers serve side by side: the table answers first." in text


def test_status_prints_what_route_status_returns(tmp_path, announced, capsys):
    expected = []
    for route in route_status(state_path=tmp_path / "state.db"):
        expected.append(f"{route.route_key}: {route.stage.value}")
        for c in route.history:
            expected.append(f"  {c.ts}  {c.from_stage} -> {c.to_stage}  {c.evidence}".rstrip())

    assert _output(capsys, "status", "--state", str(tmp_path)).splitlines() == expected


def test_scout_prints_the_verdict_and_its_figures(tmp_path, announced, capsys):
    recorder = CorpusRecorder(tmp_path / "state.db")
    for i in range(10):
        recorder.append("mixed", '"a"', str(i), True)
        recorder.append("mixed", '"b"', "0", True)
    for route in ("split", "split:redacted"):
        for given, answer in [("a", "0"), ("a", "1"), *[("b", "0")] * 20]:
            recorder.append(route, f'"{given}"', answer, True)

    lines = _output(capsys, "scout", "--state", str(tmp_path)).splitlines()

    assert [re.split(r" {2,}", line) for line in lines[1:]] == [
        ["mixed", "rejected", "corpus_thin", "10", "50.0%"],
        ["once", "rejected", "corpus_thin", "1", "unknown"],
        ["split", "accepted", "-", "20", "50.0%"],
        ["split:redacted", "rejected", "determinism_below_threshold", "22", "50.0%"],
        ["triage", "accepted", "-", "20", "100.0%"],
    ]


def test_report_prints_the_rendered_report(tmp_path, announced, capsys):
    store = tmp_path / "state.db"
    rows = crystallization_report(state_path=store)
    only = [row for row in rows if row.route_key == "triage"]
    assert (len(rows), len(only)) == (2, 1)

    assert _output(capsys, "report", "--state", str(store)) == render_report(rows) + "\n"
    assert _output(capsys, "report", "triage", "--state", str(store)) == render_report(only) + "\n"


@pytest.mark.parametrize("command", COMMANDS)
def test_command_reads_the_store_in_the_current_folder(
    tmp_path, announced, monkeypatch, capsys, command
):
    monkeypatch.chdir(tmp_path)
    before = _files(tmp_path)

    assert "triage" in _output(capsys, command)

    assert _files(tmp_path) == before


@pytest.mark.parametrize("command", COMMANDS)
def test_command_reads_an_older_store_without_upgrading_it(tmp_path, announced, capsys, command):
    store = tmp_path / "state.db"
    expected = _output(capsys, command, "--state", str(store))
    with closing(sqlite3.connect(store, isolation_level=None)) as db:
        triggers = db.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall()
        for (name,) in triggers:
            db.execute(f'DROP TRIGGER "{name}"')
        for table in ("answers", "corpus_totals", "outcomes", "summarized"):
            db.execute(f"DROP TABLE {table}")
        db.execute("ALTER TABLE history DROP COLUMN cause")
    before = _files(tmp_path)

    assert _output(capsys, command, "--state", str(store)) == expected

    assert _files(tmp_path) == before


@pytest.mark.parametrize("command", COMMANDS)
def test_command_refuses_what_it_cannot_read_in_one_line(tmp_path, announced, capsys, command):
    text_file = tmp_path / "notes.txt"
    text_file.write_text("This is a text file.\n" * 100, encoding="utf-8")
    before = _files(tmp_path)

    for argv, reason in (
        (["--state", str(tmp_path / "missing" / "state.db")], "no store at"),
        (["nope", "--state", str(tmp_path)], "no route 'nope'"),
        (["--state", str(text_file)], "not a database"),
    ):
        assert cli.main([command, *argv]) == 1
        out, err = capsys.readouterr()
        assert out == ""
        assert len(err.splitlines()) == 1
        assert reason in err

    assert _files(tmp_path) == before


def _store_word(store: Path, route: str, word: str) -> None:
    """Store `word` as the route's stage, as another version might."""
    state = StateStore(store)
    state.set_stage(route, word)
    state.persist()


@pytest.mark.parametrize("word", ["paused", ""])
def test_a_stage_this_version_does_not_know_hides_no_route(tmp_path, announced, capsys, word):
    store = tmp_path / "state.db"

    def cells(*argv: str) -> list[list[str]]:
        lines = _output(capsys, *argv, "--state", str(store)).splitlines()
        return [re.split(r" {2,}", line) for line in lines]

    old_statuses = route_status(state_path=store)
    old_report = crystallization_report(state_path=store)
    old_status, old_scout, old_table = (cells(command) for command in COMMANDS)
    CorpusRecorder(store).append("later", '"a"', '"A"', True)
    _store_word(store, "later", word)
    before = _files(tmp_path)

    later = RouteStatus("later", UnknownStage(word), ())
    assert route_status(state_path=store) == [later, *old_statuses]
    assert route_status(state_path=store, route_key="later") == [later]
    first, *others = crystallization_report(state_path=store)
    assert (first.route_key, first.stage) == ("later", UnknownStage(word))
    assert others == old_report

    shown = f"'{word}' (not known to this version)"
    line = [f"later: {shown}"]
    scouted = ["later", "rejected", "corpus_thin", "1", "unknown"]
    reported = ["later", shown, *["unknown"] * 6]
    assert cells("status") == [line, *old_status]
    assert cells("scout") == [old_scout[0], scouted, *old_scout[1:], line]
    assert cells("report") == [old_table[0], reported, *old_table[1:]]
    assert cells("status", "later") == [line]
    assert cells("scout", "later") == [old_scout[0], scouted, line]
    assert cells("report", "later") == [old_table[0], reported]

    assert _files(tmp_path) == before
    assert _stored(tmp_path, "later")[0] == word


def test_the_guide_shows_every_command():
    guide = (REPO / "docs" / "guide.md").read_text(encoding="utf-8")
    shown = re.findall(r"^ai-crystallization (\w+)", guide, flags=re.MULTILINE)
    assert shown == [*COMMANDS, *ACTIONS, "loop"]


APP = """
from pathlib import Path

from pydantic import BaseModel

from ai_crystallization import CrystalRegistry, Route, crystallize


class Text(BaseModel):
    text: str


ROUTE = Route("triage", Text, Text, "Put the text in capitals.")


@crystallize(crystals=CrystalRegistry(), root=Path("elsewhere"), name="labels")
def labels(text: str) -> str:
    raise AssertionError("a build must not call the function")
"""


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The current folder: `cli_app.py`, and a store with three recorded calls of each route."""
    (tmp_path / "cli_app.py").write_text(APP, encoding="utf-8")
    recorder = CorpusRecorder(tmp_path / "state.db")
    for _ in range(3):
        recorder.append("triage", '{"text":"a"}', '{"text":"A"}', True)
        recorder.append("labels", '{"text":"a"}', '{"result":"A"}', True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr("socket.socket", _refuse)
    monkeypatch.setattr("ai_crystallization.agent.configured_model", _refuse)
    yield tmp_path
    sys.modules.pop("cli_app", None)


def _put(folder: Path, stage: Stage, *outcomes: str, route: str = "triage") -> None:
    """Store `stage` for the route, and one shadow row of candidate `c1` per outcome."""
    store = StateStore(folder / "state.db")
    store.load()
    store.set_stage(route, stage.value)
    if stage is Stage.SERVING:
        store.set_promoted_candidate(route, "c1")
    store.persist()
    for outcome in outcomes:
        append_row(folder / "state.db", ShadowRow(0.0, route, outcome, [], candidate="c1"))


def _stored(folder: Path, route: str) -> tuple[str, str | None, list[StoredCandidate]]:
    store = StateStore(folder / "state.db")
    store.load()
    state = store.get_route(route)
    assert state is not None
    return state.stage, state.promoted_candidate, store.read_candidates(route)


def _assert_refused(
    folder: Path, capsys: pytest.CaptureFixture[str], argv: list[str], *reasons: str
) -> None:
    """The command exits with 1, says why in one line and changes no file."""
    before = _files(folder)
    assert cli.main(argv) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert len(err.splitlines()) == 1
    for reason in reasons:
        assert reason in err
    assert _files(folder) == before


def _argument(action: str) -> str:
    return "cli_app:ROUTE" if action == "build" else "triage"


@pytest.mark.parametrize(("name", "route"), [("ROUTE", "triage"), ("labels", "labels")])
def test_build_stores_a_candidate_and_moves_a_scouted_route(folder, capsys, name, route):
    _put(folder, Stage.SCOUTED, route=route)

    _output(capsys, "build", f"cli_app:{name}")

    stage, _, [candidate] = _stored(folder, route)
    assert (stage, candidate.version, len(candidate.table)) == ("built", 1, 1)
    [status] = route_status(state_path=folder / "state.db", route_key=route)
    assert [(c.from_stage, c.to_stage) for c in status.history] == [("scouted", "built")]
    assert not (folder / "elsewhere").exists()


@pytest.mark.parametrize(
    ("action", "before", "outcomes", "after", "promoted", "evidence"),
    [
        (
            "promote",
            Stage.SHADOWING,
            ["match"] * 20 + ["miss"],
            Stage.SERVING,
            "c1",
            "promote command, shadow window: 20 matches, 0 diffs, 1 misses",
        ),
        ("demote", Stage.SERVING, [], Stage.SHADOWING, None, "demote command"),
        ("retire", Stage.SERVING, [], Stage.RETIRED, "c1", "retire command"),
    ],
)
def test_action_makes_its_one_move(
    folder, capsys, action, before, outcomes, after, promoted, evidence
):
    _put(folder, before, *outcomes)

    assert _output(capsys, action, "triage") == f"triage: {before.value} -> {after.value}\n"

    assert _stored(folder, "triage")[:2] == (after.value, promoted)
    [status] = route_status(state_path=folder / "state.db", route_key="triage")
    assert [(c.from_stage, c.to_stage, c.evidence, c.cause) for c in status.history] == [
        (before.value, after.value, evidence, StageCause.MANUAL)
    ]


@pytest.mark.parametrize(
    ("action", "stage", "outcomes", "reasons"),
    [
        ("promote", Stage.SHADOWING, [], ["window 0 < min 20 matches"]),
        ("promote", Stage.SHADOWING, ["match"] * 19, ["window 19 < min 20 matches"]),
        ("promote", Stage.SHADOWING, ["match"] * 20 + ["diff"], ["window has 1 diff rows"]),
        ("promote", None, [], ["cannot promote", "route is"]),
        ("promote", Stage.BUILT, [], ["cannot promote", "route is"]),
        ("promote", Stage.SERVING, [], ["cannot promote", "route is"]),
        ("build", None, [], ["cannot build", "route is"]),
        ("build", Stage.RETIRED, [], ["cannot build", "route is"]),
        ("demote", None, [], ["cannot demote from"]),
        ("demote", Stage.SHADOWING, [], ["cannot demote from"]),
        ("retire", None, [], ["cannot retire", "route is"]),
        ("retire", Stage.SHADOWING, ["match"] * 20, ["cannot retire", "route is"]),
        ("retire", Stage.RETIRED, [], ["RETIRED is terminal"]),
    ],
)
def test_refused_action_changes_nothing(folder, capsys, action, stage, outcomes, reasons):
    if stage is not None:
        _put(folder, stage, *outcomes)

    _assert_refused(folder, capsys, [action, _argument(action)], *reasons)


def test_demote_hands_the_next_call_back_to_the_function(tmp_path, capsys):
    asked = []

    @crystallize(
        crystals=CrystalRegistry(),
        root=tmp_path,
        name="triage",
        min_rows=3,
        canary_rng=lambda: 0.99,  # no background check
    )
    def triage(ticket: str) -> str:
        asked.append(ticket)
        return ticket.upper()

    for _ in range(5):
        triage("a")
    assert asked == ["a"] * 4  # code answered the fifth call

    moved = _output(capsys, "demote", "triage", "--state", str(tmp_path))
    assert moved == "triage: serving -> shadowing\n"

    assert triage("a") == "A"
    assert asked == ["a"] * 5


def test_a_demoted_route_is_held_until_the_promote_command(tmp_path, capsys):
    asked = []

    def program(name: str) -> Callable[[str], str]:
        @crystallize(
            crystals=CrystalRegistry(),
            root=tmp_path,
            name=name,
            min_rows=3,
            min_window=4,
            canary_rng=lambda: 0.99,  # no background check
        )
        def answer(ticket: str) -> str:
            asked.append(name)
            return ticket.upper()

        return answer

    def status(name: str) -> list[str]:
        return _output(capsys, "status", name, "--state", str(tmp_path)).splitlines()

    held, free = program("held"), program("free")
    for _ in range(8):
        held("a")
        free("a")
    assert [status(name)[0] for name in ("held", "free")] == ["held: serving", "free: serving"]

    _output(capsys, "demote", "held", "--state", str(tmp_path))
    store = StateStore(tmp_path / "state.db")
    store.load()
    demote_persisted(store, "free", Stage.SERVING, cause=StageCause.CANARY_DIFF)
    before = status("held")
    assert (before[0], len(before)) == ("held: shadowing (held by hand)", 6)

    asked.clear()
    for function in (held, free, program("held")):  # the last one is a restarted program
        for _ in range(5):
            function("a")
    assert (asked.count("held"), asked.count("free")) == (10, 4)
    assert status("held") == before
    assert status("free")[0] == "free: serving"

    _output(capsys, "promote", "held", "--state", str(tmp_path))
    assert status("held")[0] == "held: serving"
    asked.clear()
    assert held("a") == "A"
    assert asked == []


def test_the_help_of_demote_says_that_it_holds(capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["demote", "--help"])

    assert stopped.value.code == 0
    text = " ".join(capsys.readouterr().out.split())  # the help wraps at the terminal width
    assert "stays until you promote it by hand" in text


def test_promote_needs_one_match_for_a_table_and_twenty_when_redacting(folder, capsys):
    _put(folder, Stage.SCOUTED)
    _output(capsys, "build", "cli_app:ROUTE")
    [table] = _stored(folder, "triage")[2]
    for route in ("triage", "triage:redacted"):
        _put(folder, Stage.SHADOWING, route=route)
        row = ShadowRow(0.0, route, "match", [], candidate=table.identity)
        append_row(folder / "state.db", row)

    assert _output(capsys, "promote", "triage") == "triage: shadowing -> serving\n"
    assert _stored(folder, "triage")[:2] == ("serving", table.identity)
    _assert_refused(folder, capsys, ["promote", "triage:redacted"], "window 1 < min 20 matches")


def test_the_help_of_promote_states_both_windows(capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["promote", "--help"])

    assert stopped.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "at least 1 match for a table built from the record" in text
    assert "at least 20 matches for any other candidate or a route that redacts" in text


@pytest.mark.parametrize("action", ACTIONS)
@pytest.mark.parametrize("stage", ["polishing", ""])
def test_action_refuses_a_stage_it_does_not_know(folder, capsys, action, stage):
    store = StateStore(folder / "state.db")
    store.set_stage("triage", stage)
    store.persist()

    _assert_refused(folder, capsys, [action, _argument(action)], repr(stage))

    assert _stored(folder, "triage")[0] == stage


def test_build_refuses_a_record_without_one_usable_output(folder, capsys):
    _put(folder, Stage.SCOUTED)
    CorpusRecorder(folder / "state.db").append("triage", '{"text":"a"}', '{"text":"B"}', True)

    _assert_refused(
        folder,
        capsys,
        ["build", "cli_app:ROUTE"],
        "no input was recorded three times with one usable output",
    )


@pytest.mark.parametrize("action", ACTIONS)
def test_action_refuses_an_unknown_route_and_a_missing_store(folder, capsys, action):
    CorpusRecorder(folder / "other.db").append("other", '"a"', '"A"', True)

    for state, reason in (("other.db", "no route"), ("missing/state.db", "no store at")):
        argv = [action, _argument(action), "--state", str(folder / state)]
        _assert_refused(folder, capsys, argv, reason)


@pytest.mark.parametrize("name", ["no_such_module:ROUTE", "cli_app:nope", "cli_app:Text"])
def test_build_refuses_a_name_that_is_no_route(folder, capsys, name):
    _assert_refused(folder, capsys, ["build", name], name)


@pytest.mark.parametrize("action", ACTIONS)
def test_action_has_no_option_but_the_store(capsys, action):
    with pytest.raises(SystemExit) as stopped:
        cli.main([action, "--help"])

    assert stopped.value.code == 0
    # Option lines are indented by two; the names end where the help text starts.
    lines = re.findall(r"^  (-.*?)(?:  |$)", capsys.readouterr().out, flags=re.MULTILINE)
    names = [name for line in lines for name in re.findall(r"(?<!\S)--?[\w-]+", line)]
    assert names == ["-h", "--help", "--state"]
