"""Only the exact candidate that earned promotion answers on a SERVING route (hermetic)."""

from __future__ import annotations

import functools
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import BaseModel

import ai_crystallization
from ai_crystallization import (
    Crystal,
    CrystalRegistry,
    Route,
    Stage,
    TransitionRefused,
    crystallize,
    read_ledger,
    serve,
    shadow_window,
)
from ai_crystallization.crystal import candidate_identity
from ai_crystallization.lifecycle import advance_persisted, demote_persisted
from ai_crystallization.shadow import ShadowRow, append_row
from ai_crystallization.state import StateStore

pytestmark = pytest.mark.unit


class GreetIn(BaseModel):
    name: str


class GreetOut(BaseModel):
    greeting: str


ROUTE = Route(
    key="greet",
    input_schema=GreetIn,
    output_schema=GreetOut,
    instructions="Return a greeting for the given name.",
)
FLAGS = {"reveal": False}  # candidates agree with live until told to show who answered

FIRST = """
def greet(payload):
    return GreetOut(greeting="first" if FLAGS["reveal"] else "live")
"""
SECOND = FIRST.replace("first", "second")


def _load(source: str, name: str = "greet"):
    """The function as a module named `candidates` would define it."""
    namespace = {"__name__": "candidates", "GreetOut": GreetOut, "FLAGS": FLAGS}
    exec(compile(source, "candidates.py", "exec", dont_inherit=True), namespace)
    return namespace[name]


def _registry(impl) -> CrystalRegistry:
    """A fresh registry, as after a restart."""
    crystals = CrystalRegistry()
    assert crystals.register(Crystal(route_key="greet", impl=impl)).version == 1
    return crystals


class Lab:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.state = root / "state.db"
        self.shadow = root / "state.db"

    def store(self) -> StateStore:
        store = StateStore(self.state)
        store.load()
        return store

    def promoted(self) -> str | None:
        return self.store().get_route("greet").promoted_candidate

    def call(self, crystals: CrystalRegistry) -> str:
        return serve(
            ROUTE,
            GreetIn(name="Amir"),
            state_path=self.state,
            crystals=crystals,
            live=lambda payload: GreetOut(greeting="live"),
            canary_rng=lambda: 0.99,
        ).greeting

    def keep_shadow_rows(self, count: int) -> None:
        """Delete every shadow row but the first `count`."""
        with closing(sqlite3.connect(self.shadow)) as db, db:
            db.execute(
                "DELETE FROM shadow_ledger WHERE id NOT IN "
                "(SELECT id FROM shadow_ledger ORDER BY id LIMIT ?)",
                (count,),
            )

    def who(self, crystals: CrystalRegistry) -> str:
        """Who answers, without leaving evidence behind."""
        before = len(read_ledger(self.shadow))
        FLAGS["reveal"] = True
        try:
            return self.call(crystals)
        finally:
            FLAGS["reveal"] = False
            self.keep_shadow_rows(before)

    def promote(self, min_window: int = 1) -> None:
        window = shadow_window(self.shadow, "greet")
        advance_persisted(
            self.store(), "greet", Stage.SHADOWING, window=window, min_window=min_window
        )

    def demote(self) -> None:
        demote_persisted(self.store(), "greet", Stage.SERVING)

    def force_stage(self, stage: Stage) -> None:
        """A new state with this stage only: no promoted candidate and no history. The
        shadow rows stay."""
        if self.state.exists():
            with closing(sqlite3.connect(self.state)) as db, db:
                for table in ("routes", "history", "spent_evidence", "candidates", "corpus"):
                    db.execute(f"DELETE FROM {table}")
        store = self.store()
        store.set_stage("greet", stage.value)
        store.persist()

    def serving(self, source: str) -> CrystalRegistry:
        """Promote `source` on one shadow row of its own."""
        crystals = _registry(_load(source))
        self.force_stage(Stage.SHADOWING)
        assert self.call(crystals) == "live"
        self.promote()
        return crystals


@pytest.fixture
def lab(tmp_path) -> Lab:
    return Lab(tmp_path)


def test_identity_is_the_same_in_every_process(tmp_path):
    source = """
def greet(payload, *, limit=3):
    def pick(name):
        return name in {"amir", "bea", "cleo", "dara", "eli"}
    return pick(payload)
"""
    (tmp_path / "candidates.py").write_text(source)
    package_root = Path(ai_crystallization.__file__).parents[1]
    script = (
        "from candidates import greet\n"
        "from ai_crystallization.crystal import candidate_identity\n"
        "print(candidate_identity(greet))"
    )
    printed = [
        subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
            env=os.environ
            | {
                "PYTHONHASHSEED": seed,
                "PYTHONPATH": os.pathsep.join([str(tmp_path), str(package_root)]),
            },
        ).stdout.strip()
        for seed in ("1", "2")
    ]
    identity = candidate_identity(_load(source))
    assert identity.startswith("candidates.greet@")
    assert printed == [identity, identity]


BASE = """
def greet(payload, times=1, *, limit=1):
    def inner(x):
        return x + 1
    return (inner(2), payload.name, "text")
"""


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('"text"', '"other"'),
        ("x + 1", "x + 5"),
        ("payload.name", "payload.nick"),
        ("times=1", "times=2"),
        ("limit=1", "limit=True"),
    ],
    ids=["constant", "nested", "attribute", "default", "keyword-default-type"],
)
def test_changed_code_is_a_different_candidate_at_the_same_version(old, new):
    assert BASE.count(old) == 1
    before = _registry(_load(BASE)).get("greet")
    after = _registry(_load(BASE.replace(old, new))).get("greet")
    assert before.version == after.version == 1
    assert None not in (before.identity, after.identity)
    assert before.identity != after.identity


def test_moving_or_running_code_keeps_the_identity():
    impl = _load(FIRST)
    identity = candidate_identity(impl)
    moved = "# moved\n\n\n" + FIRST.replace(":\n", ":\n    # a comment\n\n", 1)
    assert candidate_identity(_load(moved)) == identity
    for _ in range(5000):  # long enough for the interpreter to specialize the bytecode
        impl(None)
    assert candidate_identity(impl) == identity


def _capturing(value):
    def impl(payload):
        return value

    return impl


def _two_arguments(value, payload=None, **options):
    return value


def test_captured_and_bound_values_are_part_of_the_identity():
    values = [
        None,
        True,
        1,
        1.0,
        "1",
        b"1",
        (1, (2, frozenset({"a", "b"}))),
        (1, (2, frozenset({"a", "c"}))),
        10**5000,
    ]

    def impls():
        return (
            [_capturing(value) for value in values]
            + [functools.partial(_two_arguments, value) for value in values]
            + [
                functools.partial(_two_arguments, value=1),
                _two_arguments,
                functools.partial(_two_arguments, 1, a=1, b=2),
            ]
        )

    identities = [candidate_identity(impl) for impl in impls()]
    assert None not in identities
    assert len(set(identities)) == len(identities)
    assert [candidate_identity(impl) for impl in impls()] == identities
    assert candidate_identity(functools.partial(_two_arguments, 1, b=2, a=1)) == identities[-1]


def test_rebinding_a_captured_variable_changes_the_identity():
    value = "before"

    def impl(payload):
        return value

    crystal = _registry(impl).get("greet")
    before = crystal.identity
    value = "after"
    assert None not in (before, crystal.identity)
    assert crystal.identity != before


class _Callable:
    def __call__(self, payload):
        return GreetOut(greeting="object" if FLAGS["reveal"] else "live")

    def method(self, payload):
        return self(payload)


UNSTABLE = pytest.mark.parametrize(
    "impl",
    [
        _Callable(),
        _Callable().method,
        functools.lru_cache(_load(FIRST)),
        len,
        _capturing(["mutable"]),
        _capturing(_Callable()),
        functools.partial(_two_arguments, {"mutable": 1}),
    ],
    ids=[
        "object",
        "method",
        "lru-cache",
        "builtin",
        "captured-list",
        "captured-instance",
        "partial-dict",
    ],
)


@UNSTABLE
def test_candidate_without_a_stable_identity_still_registers(impl):
    assert _registry(impl).get("greet").identity is None


def test_promotion_persists_the_identity_and_demotion_clears_it(lab):
    crystals = lab.serving(FIRST)
    assert lab.promoted() == crystals.get("greet").identity is not None
    lab.demote()
    assert lab.promoted() is None


@pytest.mark.parametrize("restart", [False, True], ids=["same-process", "after-restart"])
def test_replacement_answers_only_after_its_own_promotion(lab, restart):
    crystals = lab.serving(FIRST)
    assert lab.who(crystals) == "first"
    if restart:
        crystals = _registry(_load(SECOND))
    else:
        crystals.register(Crystal(route_key="greet", impl=_load(SECOND)))
    assert lab.who(crystals) == "live"
    assert lab.call(crystals) == "live"
    assert [r.candidate for r in read_ledger(lab.shadow)][1:] == [crystals.get("greet").identity]
    assert lab.who(crystals) == "live"  # evidence alone does not promote
    lab.demote()
    assert lab.who(crystals) == "live"
    lab.promote()
    assert lab.who(crystals) == "second"


def test_unchanged_candidate_keeps_serving_after_a_restart(lab):
    lab.serving(FIRST)
    assert lab.who(_registry(_load(FIRST))) == "first"


def test_predecessors_rows_are_not_evidence_for_a_replacement(lab):
    crystals = lab.serving(FIRST)
    lab.demote()
    for _ in range(5):
        lab.call(crystals)
    lab.promote(min_window=5)  # the row that promoted it before the demotion is used up
    replacement = _registry(_load(SECOND))
    lab.call(replacement)
    window = shadow_window(lab.shadow, "greet")
    assert (window.total, window.matches) == (1, 1)
    assert window.candidate == replacement.get("greet").identity
    lab.demote()
    with pytest.raises(TransitionRefused, match="window 1 < min 2"):
        lab.promote(min_window=2)


def test_promoting_before_the_replacement_ran_does_not_promote_it(lab):
    first = lab.serving(FIRST)
    replacement = _registry(_load(SECOND))
    lab.demote()
    lab.call(first)
    lab.promote()  # the only evidence is the first candidate's
    assert lab.promoted() == first.get("greet").identity
    assert lab.who(replacement) == "live"


def test_state_written_before_the_promoted_candidate_returns_live_until_promoted(lab):
    lab.force_stage(Stage.SERVING)
    assert lab.promoted() is None
    crystals = _registry(_load(FIRST))
    assert lab.who(crystals) == "live"
    assert lab.call(crystals) == "live"
    lab.demote()
    lab.promote()
    assert lab.who(crystals) == "first"


def test_shadow_rows_written_before_the_candidate_are_not_counted(lab):
    for _ in range(3):
        append_row(lab.shadow, ShadowRow(1.0, "greet", "match", []))
    window = shadow_window(lab.shadow, "greet")
    assert (window.total, window.candidate) == (3, None)
    lab.force_stage(Stage.SHADOWING)
    crystals = _registry(_load(FIRST))
    lab.call(crystals)
    window = shadow_window(lab.shadow, "greet")
    assert (window.total, window.candidate) == (1, crystals.get("greet").identity)


def test_candidate_without_a_stable_identity_never_serves(lab):
    crystals = _registry(_Callable())
    lab.force_stage(Stage.SERVING)
    assert lab.who(crystals) == "live"
    assert lab.call(crystals) == "live"
    lab.demote()
    lab.promote()
    assert lab.store().get_route("greet").stage == "serving"
    assert lab.promoted() is None
    assert lab.who(crystals) == "live"


def test_crystallize_promotes_the_users_candidate_not_its_wrapper(lab):
    crystals = CrystalRegistry()

    @crystallize(crystals=crystals, root=lab.root, name="greet", canary_rng=lambda: 0.99)
    def greet(name: str) -> str:
        return "live"

    def who() -> str:
        FLAGS["reveal"] = True
        try:
            return greet("Amir")
        finally:
            FLAGS["reveal"] = False

    lab.force_stage(Stage.SHADOWING)
    recorded = []
    for answer in ("first", "second"):
        impl = _load(f'def greet(p):\n    return "{answer}" if FLAGS["reveal"] else "live"\n')
        crystals.register(Crystal(route_key="greet", impl=impl))
        if recorded:  # the route is SERVING, promoted for the first candidate
            assert who() == "live"
            lab.keep_shadow_rows(0)  # drop the diff that revealing the answer caused
            assert greet("Amir") == "live"
            lab.demote()
        else:
            assert greet("Amir") == "live"
        lab.promote()
        assert who() == answer
        assert lab.promoted() == candidate_identity(impl)
        recorded.append(lab.promoted())
    assert None not in recorded
    assert recorded[0] != recorded[1]


def _identity_warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "no stable identity" in r.getMessage()]


@pytest.mark.parametrize("value", [{"key": "private"}, ["private"]], ids=["dict", "list"])
def test_each_candidate_without_a_stable_identity_is_warned_about_once(lab, caplog, value):
    crystals = _registry(_capturing(value))
    for _ in range(3):
        assert lab.call(crystals) == "live"
    [warning] = _identity_warnings(caplog)
    assert "_capturing.<locals>.impl of route 'greet' can never answer" in warning
    assert "it has no stable identity, because of what it captures" in warning
    assert "private" not in caplog.text

    crystals.register(Crystal(route_key="greet", impl=_capturing(value)))
    for _ in range(3):
        lab.call(crystals)
    assert len(_identity_warnings(caplog)) == 2


@pytest.mark.parametrize(
    ("value", "count"), [({"Amir": "live"}, 1), ("live", 0)], ids=["dict", "stable"]
)
def test_decorated_function_warns_only_without_a_stable_identity(lab, caplog, value, count):
    crystals = CrystalRegistry()
    crystals.register(Crystal(route_key="greet", impl=_capturing(value)))

    @crystallize(crystals=crystals, root=lab.root, name="greet", canary_rng=lambda: 0.99)
    def greet(name: str) -> str:
        return "live"

    assert [greet("Amir") for _ in range(3)] == ["live"] * 3
    assert len(_identity_warnings(caplog)) == count


def test_concurrent_first_calls_give_one_warning(lab, caplog):
    crystals = _registry(_capturing(["mutable"]))
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda _: lab.call(crystals), range(8))) == ["live"] * 8
    assert len(_identity_warnings(caplog)) == 1
