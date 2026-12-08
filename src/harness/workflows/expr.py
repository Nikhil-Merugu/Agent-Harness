"""Safe Jinja2-style expression & template evaluator for declarative workflows."""
from __future__ import annotations

import ast
import importlib
import operator
import re
from collections.abc import Callable, Mapping
from typing import Any

_TEMPLATE_SINGLE_RE = re.compile(r"\A\s*\{\{(.*?)\}\}\s*\Z", re.DOTALL)
_TEMPLATE_INLINE_RE = re.compile(r"\{\{(.*?)\}\}", re.DOTALL)
_IF_THEN_ELSE_RE = re.compile(
    r"\A\s*if\s+(.+?)\s+then\s+(.+?)\s+else\s+(.+?)\s*\Z",
    re.DOTALL | re.IGNORECASE,
)

_SAFE_BUILTINS: dict[str, Any] = {
    "true": True,
    "false": False,
    "null": None,
    "none": None,
    "True": True,
    "False": False,
    "None": None,
}

_SAFE_FILTERS: dict[str, Callable[..., Any]] = {
    "length": len,
    "len": len,
    "lower": lambda v: str(v).lower(),
    "upper": lambda v: str(v).upper(),
    "strip": lambda v: str(v).strip(),
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "sum": sum,
    "first": lambda v: next(iter(v), None),
    "last": lambda v: (v[-1] if v else None),
    "default": lambda v, d="": d if v is None else v,
}

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_CMP_OPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


class ExpressionEvaluationError(ValueError):
    """Raised when a workflow branch or loop expression cannot be parsed or evaluated."""


class _MissingSentinel:
    def __bool__(self) -> bool:
        return False

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _MissingSentinel) or other is None


_MISSING = _MissingSentinel()


def _resolve_name(name: str, ctx: Mapping[str, Any]) -> Any:
    if name in ctx:
        return ctx[name]
    if name in _SAFE_BUILTINS:
        return _SAFE_BUILTINS[name]
    return _MISSING


def _resolve_attr(obj: Any, attr: str) -> Any:
    if attr.startswith("_"):
        raise ExpressionEvaluationError(f"Access to private attribute '{attr}' is forbidden")
    if isinstance(obj, _MissingSentinel) or obj is None:
        return _MISSING
    if isinstance(obj, Mapping):
        return obj.get(attr, _MISSING)
    return getattr(obj, attr, _MISSING)


def _split_top_level_pipes(expr: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_quote: str | None = None
    escaped = False
    for ch in expr:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_quote is not None:
            buf.append(ch)
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in {"'", '"'}:
            in_quote = ch
            buf.append(ch)
            continue
        if ch in "([{":
            depth += 1
            buf.append(ch)
            continue
        if ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
            continue
        if ch == "|" and depth == 0:
            parts.append("".join(buf).strip())
            buf.clear()
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _eval_ast(node: ast.AST, ctx: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, ctx)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return _resolve_name(node.id, ctx)
    if isinstance(node, ast.List):
        return [_eval_ast(el, ctx) for el in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_ast(el, ctx) for el in node.elts)
    if isinstance(node, ast.Dict):
        return {
            _eval_ast(k, ctx): _eval_ast(v, ctx)
            for k, v in zip(node.keys, node.values, strict=True)
            if k is not None
        }
    if isinstance(node, ast.Attribute):
        base = _eval_ast(node.value, ctx)
        return _resolve_attr(base, node.attr)
    if isinstance(node, ast.Subscript):
        base = _eval_ast(node.value, ctx)
        key = _eval_ast(node.slice, ctx)
        if isinstance(base, _MissingSentinel) or base is None:
            return _MISSING
        try:
            return base[key]
        except (KeyError, IndexError, TypeError):
            return _MISSING
    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast(node.operand, ctx)
        if isinstance(node.op, ast.Not):
            return not bool(operand)
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return +operand
        raise ExpressionEvaluationError(f"Unsupported unary operator: {type(node.op).__name__}")
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            val: Any = True
            for v in node.values:
                val = _eval_ast(v, ctx)
                if not val:
                    return val
            return val
        if isinstance(node.op, ast.Or):
            val = False
            for v in node.values:
                val = _eval_ast(v, ctx)
                if val:
                    return val
            return val
    if isinstance(node, ast.IfExp):
        test_val = _eval_ast(node.test, ctx)
        return _eval_ast(node.body if test_val else node.orelse, ctx)
    if isinstance(node, ast.BinOp):
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise ExpressionEvaluationError(f"Unsupported binary operator: {type(node.op).__name__}")
        lhs = _eval_ast(node.left, ctx)
        rhs = _eval_ast(node.right, ctx)
        if isinstance(lhs, _MissingSentinel):
            lhs = 0
        if isinstance(rhs, _MissingSentinel):
            rhs = 0
        return op_fn(lhs, rhs)
    if isinstance(node, ast.Compare):
        left = _eval_ast(node.left, ctx)
        for cmp_op, comparator in zip(node.ops, node.comparators, strict=True):
            cmp_fn = _CMP_OPS.get(type(cmp_op))
            if cmp_fn is None:
                raise ExpressionEvaluationError(f"Unsupported comparison: {type(cmp_op).__name__}")
            right = _eval_ast(comparator, ctx)
            lhs_val = None if isinstance(left, _MissingSentinel) else left
            rhs_val = None if isinstance(right, _MissingSentinel) else right
            if isinstance(cmp_op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) and (
                lhs_val is None or rhs_val is None
            ):
                return False
            if not cmp_fn(lhs_val, rhs_val):
                return False
            left = right
        return True
    raise ExpressionEvaluationError(f"Forbidden expression syntax: {type(node).__name__}")


def _unwrap_expression(raw: str) -> str:
    text = raw.strip()
    m_single = _TEMPLATE_SINGLE_RE.match(text)
    if m_single is not None:
        text = m_single.group(1).strip()
    m_if = _IF_THEN_ELSE_RE.match(text)
    if m_if is not None:
        cond, then_expr, else_expr = m_if.groups()
        return f"({then_expr.strip()}) if ({cond.strip()}) else ({else_expr.strip()})"
    return text


def evaluate_expression(expr: str, context: Mapping[str, Any]) -> Any:
    """Evaluate a declarative Jinja2 / `if ... then ... else ...` workflow expression safely."""
    normalized = _unwrap_expression(expr)
    if not normalized:
        return None

    # Use real Jinja2 SandboxedEnvironment if available and syntax isn't a bare `if/then/else`
    parts = _split_top_level_pipes(normalized)
    try:
        parsed = ast.parse(parts[0], mode="eval")
        value = _eval_ast(parsed, context)
        for filter_part in parts[1:]:
            if "(" in filter_part and filter_part.endswith(")"):
                fname, raw_args = filter_part[:-1].split("(", 1)
                fn = _SAFE_FILTERS.get(fname.strip())
                if fn is None:
                    raise ExpressionEvaluationError(f"Unknown filter '{fname.strip()}'")
                arg_val = _eval_ast(ast.parse(raw_args.strip(), mode="eval"), context)
                value = fn(None if isinstance(value, _MissingSentinel) else value, arg_val)
            else:
                fn = _SAFE_FILTERS.get(filter_part)
                if fn is None:
                    raise ExpressionEvaluationError(f"Unknown filter '{filter_part}'")
                value = fn(None if isinstance(value, _MissingSentinel) else value)
        return None if isinstance(value, _MissingSentinel) else value
    except ExpressionEvaluationError:
        raise
    except SyntaxError as exc:
        # Optional fallback to jinja2.sandbox if installed for advanced Jinja syntax
        try:
            jinja_sandbox = importlib.import_module("jinja2.sandbox")
            env = jinja_sandbox.SandboxedEnvironment()
            return env.compile_expression(normalized)(**dict(context))
        except ImportError:
            raise ExpressionEvaluationError(
                f"Invalid workflow expression {expr!r}: {exc.msg}"
            ) from exc


def render_template_value(value: Any, context: Mapping[str, Any]) -> Any:
    """Recursively evaluate `{{ ... }}` expressions inside args, prompts, and payloads."""
    if isinstance(value, str):
        m_single = _TEMPLATE_SINGLE_RE.match(value)
        if m_single is not None:
            return evaluate_expression(m_single.group(1), context)
        if "{{" not in value:
            return value

        def _subst(match: re.Match[str]) -> str:
            res = evaluate_expression(match.group(1), context)
            return "" if res is None else str(res)

        return _TEMPLATE_INLINE_RE.sub(_subst, value)
    if isinstance(value, list):
        return [render_template_value(item, context) for item in value]
    if isinstance(value, tuple):
        return [render_template_value(item, context) for item in value]
    if isinstance(value, Mapping):
        return {k: render_template_value(v, context) for k, v in value.items()}
    return value


__all__ = [
    "ExpressionEvaluationError",
    "evaluate_expression",
    "render_template_value",
]
