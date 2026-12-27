"""Model-written Python source: a static check, then a run with few builtins and a step limit.

This lowers the risk of running such source. It is NOT a sandbox. Only loops, comprehensions and
calls written in the source are counted: one very large arithmetic, text or `range` operation,
or a builtin that keeps looping by itself, is not stopped.
"""

from __future__ import annotations

import ast
import builtins
import functools
import json
from types import CodeType
from typing import Any

from .crystal import CrystalMiss
from .routes import Route

STEP_LIMIT = 100_000  # loop rounds and function calls, per answer

PURE_BUILTINS = frozenset(
    """
    abs all any bool chr dict divmod enumerate filter float frozenset int isinstance len list map
    max min next ord range reversed round set sorted str sum tuple zip
""".split()
)

# Not `format` or `format_map`: their templates read any attribute.
METHODS = frozenset(
    """
    add append capitalize casefold center copy count difference discard endswith extend find get
    index insert intersection isalnum isalpha isascii isdecimal isdigit isdisjoint islower
    isnumeric isspace issubset issuperset istitle isupper is_integer items join keys ljust lower
    lstrip partition pop removeprefix removesuffix replace reverse rfind rindex rjust rpartition
    rsplit rstrip setdefault sort split splitlines startswith strip swapcase title union update
    upper values zfill
""".split()
)

_NODES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.AnnAssign,
    ast.AugAssign,
    ast.For,
    ast.While,
    ast.If,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.Expr,
    ast.BoolOp,
    ast.NamedExpr,
    ast.BinOp,
    ast.UnaryOp,
    ast.Lambda,
    ast.IfExp,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Compare,
    ast.Call,
    ast.keyword,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.Constant,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Starred,
    ast.Name,
    ast.List,
    ast.Tuple,
    ast.Load,
    ast.Store,
    ast.boolop,
    ast.operator,
    ast.unaryop,
    ast.cmpop,
)


class SourceRefused(Exception):
    """The source is not one function made only of allowed constructs. It was not run."""


def _bound_name(node: ast.AST) -> str | None:
    """The name `node` binds, if it binds one."""
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
        return node.id
    if isinstance(node, ast.arg):
        return node.arg
    return node.name if isinstance(node, ast.FunctionDef) else None


def _check(tree: ast.Module) -> None:
    nodes = list(ast.walk(tree))
    bound = {_bound_name(node) for node in nodes} - {None}
    for node in nodes:
        name, refused = _bound_name(node), None
        if not isinstance(node, _NODES):
            refused = type(node).__name__
        elif isinstance(node, ast.comprehension) and node.is_async:
            node, refused = node.target, "async"
        elif name is not None and name.startswith("_") and name != "_":
            refused = name
        elif isinstance(node, ast.Name) and node.id not in PURE_BUILTINS | bound:
            refused = node.id
        elif isinstance(node, ast.Attribute) and node.attr not in METHODS:
            refused = f".{node.attr}"
        elif isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            refused = f"assigning to .{node.attr}"
        if refused is not None:
            raise SourceRefused(f"line {getattr(node, 'lineno', 1)}: {refused} is not allowed")
    match tree.body:
        case [
            ast.FunctionDef(
                name="answer",
                decorator_list=[],
                args=ast.arguments(
                    posonlyargs=[], args=[_], vararg=None, kwonlyargs=[], kwarg=None, defaults=[]
                ),
            )
        ]:
            return
    raise SourceRefused("the source must be exactly one function: def answer(data)")


def _step_call() -> ast.Call:
    return ast.Call(ast.Name("_step", ast.Load()), [], [])


class _CountSteps(ast.NodeTransformer):
    """Call `_step` on every loop round, comprehension round and function call."""

    def _in_body(self, node: ast.For | ast.While | ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, ast.Expr(_step_call()))
        return node

    visit_For = visit_While = visit_FunctionDef = _in_body

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        self.generic_visit(node)
        node.body = ast.BoolOp(ast.And(), [_step_call(), node.body])
        return node

    def visit_comprehension(self, node: ast.comprehension) -> ast.AST:
        self.generic_visit(node)
        node.ifs.insert(0, _step_call())
        return node


@functools.lru_cache(maxsize=64)
def _compiled(source: str) -> CodeType:
    """The only way to code that can run, so nothing unchecked is ever run."""
    try:
        tree = ast.parse(source)
        _check(tree)
        counted = ast.fix_missing_locations(_CountSteps().visit(tree))
        return compile(counted, "<generated>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise SourceRefused(f"not usable Python source: {type(exc).__name__}: {exc}") from exc


def check_source(source: str) -> None:
    """Raise SourceRefused unless `source` may run. It is not run here."""
    _compiled(source)


def _run(source: str, data: object) -> object:
    steps = 0

    def step() -> bool:
        nonlocal steps
        steps += 1
        if steps > STEP_LIMIT:
            raise RuntimeError(f"more than {STEP_LIMIT} steps")
        return True

    # New for every answer, so no state carries over.
    scope: dict[str, Any] = {
        "__builtins__": {name: getattr(builtins, name) for name in PURE_BUILTINS},
        "_step": step,
    }
    exec(_compiled(source), scope)
    return scope["answer"](data)


def route_contract(route: Route) -> str:
    """Both JSON schemas of the route as one text."""
    return json.dumps(
        [route.input_schema.model_json_schema(), route.output_schema.model_json_schema()],
        sort_keys=True,
    )


def source_output(source: str, contract: str, input_json: str) -> str:
    """The answer of `source` to `input_json`, as JSON. None is a CrystalMiss.

    `contract` (see `route_contract`) is not used here on purpose: as a bound argument it makes
    `Crystal.identity` change when a schema of the route changes.
    """
    answer = _run(source, json.loads(input_json))
    if answer is None:
        raise CrystalMiss("the generated function does not cover this input")
    return json.dumps(answer)
