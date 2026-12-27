"""ai-crystallization: LLM-served routes progressively hardened into
deterministic code behind a shadow agent."""

from .agent import (
    DEFAULT_MODEL,
    ModelCallFailed,
    ModelReply,
    ModelReplyInvalid,
    configured_model,
    fake_model,
    serve_route,
)
from .announcements import StageCause, StageChange
from .build import BuildResult, ShadowEntryRefused, build_candidate, enter_shadow
from .calls import CallRow, TokenUsage, read_calls, report_usage
from .canary import wait_for_comparisons
from .corpus import CorpusRecorder, read_corpus
from .crystal import Crystal, CrystalMiss, CrystalRegistry
from .decorator import crystallize
from .dispatch import serve
from .generate import GenerateResult, generate_candidate
from .lifecycle import Stage, TransitionLost, TransitionRefused, advance, demote, shadow_window
from .loop import LoopResult, run_loop
from .replay import ReplayMismatch, ReplayResult, replay_corpus
from .report import (
    RouteReport,
    RouteStatus,
    UnknownStage,
    crystallization_report,
    render_report,
    route_status,
)
from .routes import Route, RouteExists, RouteRegistry
from .shadow import ShadowRow, read_ledger, serve_with_shadow

__all__ = [
    "DEFAULT_MODEL",
    "ModelCallFailed",
    "ModelReply",
    "ModelReplyInvalid",
    "configured_model",
    "fake_model",
    "serve_route",
    "BuildResult",
    "ShadowEntryRefused",
    "build_candidate",
    "enter_shadow",
    "GenerateResult",
    "generate_candidate",
    "LoopResult",
    "run_loop",
    "ReplayMismatch",
    "ReplayResult",
    "replay_corpus",
    "CallRow",
    "TokenUsage",
    "read_calls",
    "report_usage",
    "CorpusRecorder",
    "read_corpus",
    "Crystal",
    "CrystalMiss",
    "CrystalRegistry",
    "crystallize",
    "serve",
    "wait_for_comparisons",
    "Stage",
    "StageCause",
    "StageChange",
    "TransitionLost",
    "TransitionRefused",
    "advance",
    "demote",
    "shadow_window",
    "RouteReport",
    "RouteStatus",
    "UnknownStage",
    "crystallization_report",
    "render_report",
    "route_status",
    "Route",
    "RouteExists",
    "RouteRegistry",
    "ShadowRow",
    "read_ledger",
    "serve_with_shadow",
]
