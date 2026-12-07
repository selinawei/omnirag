"""Exact decimal arithmetic over a small expression language; every value is registered as `calc:` evidence."""

from __future__ import annotations

import ast
from collections.abc import Callable
from decimal import ROUND_HALF_UP, Decimal, DecimalException, getcontext, localcontext
from typing import Any

from omnirag.store import Store
from omnirag.tools.base import ToolResult

PRECISION = 34
MAX_EXPONENT = 100
MAX_ROUND_DIGITS = 100
FUNCTIONS = ("round", "abs", "min", "max", "sum", "mean", "sqrt")


class _CalcError(Exception):
    """The expression is outside the language or its value is undefined."""


def _nonzero(b: Decimal) -> None:
    if b == 0:
        raise _CalcError("division by zero")


def _div(a: Decimal, b: Decimal) -> Decimal:
    _nonzero(b)
    return a / b


def _mod(a: Decimal, b: Decimal) -> Decimal:
    """Python semantics: the result takes the sign of the divisor."""
    _nonzero(b)
    r = a % b  # Decimal: sign of the dividend
    return r + b if r != 0 and (r < 0) != (b < 0) else r


def _floordiv(a: Decimal, b: Decimal) -> Decimal:
    """Python semantics: rounds toward negative infinity."""
    _nonzero(b)
    q, r = a // b, a % b  # Decimal: truncates toward zero
    return q - 1 if r != 0 and (r < 0) != (b < 0) else q


def _pow(a: Decimal, b: Decimal) -> Decimal:
    if b != b.to_integral_value() or abs(b) > MAX_EXPONENT:
        raise _CalcError(f"exponent must be an integer with absolute value <= {MAX_EXPONENT}, got {b}")
    if a == 0 and b < 0:
        raise _CalcError("division by zero")
    return a ** int(b)


_BINOPS: dict[type, Callable[[Decimal, Decimal], Decimal]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: _div,
    ast.FloorDiv: _floordiv,
    ast.Mod: _mod,
    ast.Pow: _pow,
}


def _round(x: Decimal, n: Decimal | int) -> Decimal:
    if isinstance(n, Decimal) and n != n.to_integral_value():
        raise _CalcError(f"round() digits must be an integer, got {n}")
    if abs(n) > MAX_ROUND_DIGITS:
        raise _CalcError(f"round() digits must be within +-{MAX_ROUND_DIGITS}, got {n}")
    return x.quantize(Decimal(1).scaleb(-int(n)), rounding=ROUND_HALF_UP)


class _Evaluator:
    """Evaluates a parsed expression; numeric literals are read from their source text, so no digit is lost."""

    def __init__(self, source: str):
        self.source = source

    def literal(self, node: ast.Constant) -> Decimal:
        v = node.value
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise _CalcError(f"unsupported constant {v!r}; only numbers are allowed")
        text = (ast.get_source_segment(self.source, node) or "").replace("_", "")
        # hex/octal/binary integers have no decimal spelling; int() reads them exactly
        d = Decimal(int(text, 0)) if text[:2].lower() in ("0x", "0o", "0b") else Decimal(text)
        ctx = getcontext()
        if d and not ctx.Emin <= d.adjusted() <= ctx.Emax:
            raise _CalcError(f"number out of range: {text}")
        return d

    def eval(self, node: ast.expr) -> Decimal:
        if isinstance(node, ast.Constant):
            return self.literal(node)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            x = self.eval(node.operand)
            return +x if isinstance(node.op, ast.UAdd) else -x
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](self.eval(node.left), self.eval(node.right))
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.Name):
            raise _CalcError(f"unknown name {node.id!r}; only numbers, operators and functions are allowed")
        raise _CalcError(f"unsupported syntax: {type(node).__name__}")

    def values(self, args: list[ast.expr]) -> list[Decimal]:
        """Arguments of min/max/sum/mean: numbers, or list/tuple literals of numbers, flattened one level."""
        out: list[Decimal] = []
        for a in args:
            out += [self.eval(e) for e in a.elts] if isinstance(a, (ast.List, ast.Tuple)) else [self.eval(a)]
        return out

    def call(self, node: ast.Call) -> Decimal:
        name = node.func.id if isinstance(node.func, ast.Name) else None
        if name not in FUNCTIONS:
            shown = name or ast.unparse(node.func)
            raise _CalcError(f"function {shown!r} is not allowed; allowed functions: {', '.join(FUNCTIONS)}")
        kwargs = {k.arg: k.value for k in node.keywords}
        if name == "round":
            if set(kwargs) - {"n"} or len(node.args) + len(kwargs) not in (1, 2) or not node.args:
                raise _CalcError("round takes (x, n=0)")
            n = node.args[1] if len(node.args) == 2 else kwargs.get("n")
            return _round(self.eval(node.args[0]), self.eval(n) if n is not None else 0)
        if kwargs:
            raise _CalcError(f"{name}() takes no keyword arguments")
        if name in ("abs", "sqrt"):
            if len(node.args) != 1:
                raise _CalcError(f"{name}() takes exactly one argument")
            x = self.eval(node.args[0])
            if name == "abs":
                return abs(x)
            if x < 0:
                raise _CalcError("sqrt of a negative number")
            return x.sqrt()
        vals = self.values(node.args)
        if not vals:
            raise _CalcError(f"{name}() of no values")
        if name == "min":
            return min(vals)
        if name == "max":
            return max(vals)
        total = sum(vals, Decimal(0))
        return total if name == "sum" else total / len(vals)


def _format(d: Decimal) -> str:
    if d == 0:
        d = abs(d)  # no negative zero
    return format(d, "f") if -PRECISION <= d.adjusted() < PRECISION else str(d)


def calculate(store: Store, expression: Any, *, places: Any = None) -> ToolResult:
    """Evaluate `expression` exactly with 34-digit decimals; `places` rounds the final value HALF_UP."""
    if not isinstance(expression, str) or not expression.strip():
        return ToolResult.failure("expression must be a non-empty string")
    if places is not None and (isinstance(places, bool) or not isinstance(places, int)):
        return ToolResult.failure(f"places must be an integer, got {places!r}")
    expr = expression.strip()
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        return ToolResult.failure(f"invalid expression: {e}")
    try:
        with localcontext(prec=PRECISION):
            value = _Evaluator(expr).eval(tree.body)
            if places is not None:
                value = _round(value, places)
            text = _format(value)
    except _CalcError as e:
        return ToolResult.failure(str(e))
    except ZeroDivisionError:
        return ToolResult.failure("division by zero")
    except DecimalException as e:
        reason = f"the value is undefined or needs more than {PRECISION} significant digits"
        return ToolResult.failure(f"arithmetic error ({type(e).__name__}): {reason}")
    except RecursionError:
        return ToolResult.failure("expression is nested too deeply")
    except ValueError as e:  # e.g. a number too large to convert
        return ToolResult.failure(f"invalid number: {e}")
    if places is not None:
        expr = f"round({expr}, {places})"
    eid = store.register_evidence("calc", {"expression": expr, "value": text})
    data = {"evidence_id": eid, "expression": expr, "value": text}
    return ToolResult(content=f"evidence: {eid}\n{expr} = {text}", evidence_ids=[eid], data=data)
