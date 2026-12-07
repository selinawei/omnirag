from decimal import Decimal

import pytest

from omnirag.store import Store
from omnirag.tools import calculate


@pytest.fixture
def store(tmp_path):
    return Store.create(tmp_path / "index")


def value(store, expression, **kw):
    res = calculate(store, expression, **kw)
    assert res.error is None, res.content
    return res.data["value"]


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("0.1+0.2", "0.3"),
        ("2**100 + 1", "1267650600228229401496703205377"),
        ("99999999999999999 * 99999999999999999", "9999999999999999800000000000000001"),
        ("round(2.675, 2)", "2.68"),
        ("round(2.5)", "3"),
        ("round(-2.5)", "-3"),
        ("round(1234.5, n=-2)", "1200"),
        ("-7 // 2", "-4"),
        ("-7 % 2", "1"),
        ("7 % -2", "-1"),
        ("10 / 4", "2.5"),
        ("2 ** -2", "0.25"),
        ("-(3 - 5) * +2", "4"),
        ("abs(-1.5)", "1.5"),
        ("min(3, 1, 2)", "1"),
        ("max([3, 1], (7,))", "7"),
        ("sum([0.1, 0.2, 0.3])", "0.6"),
        ("mean([1, 2, 3, 4])", "2.5"),
        ("sqrt(16)", "4"),
        ("1e-7 * 1", "0.0000001"),
        ("1e999", "1E+999"),
        ("0x10 + 0o10 + 0b10", "26"),
        ("1_000.5 * 2", "2001.0"),
    ],
)
def test_exact_values(store, expression, expected):
    assert value(store, expression) == expected


def test_literals_keep_every_digit(store):
    # literals are read from their source text, not through a binary float
    assert value(store, "12345678901234567.89 - 12345678901234567") == "0.89"
    assert Decimal(value(store, "0.1234567890123456789 * 10**19")) == 1234567890123456789
    assert value(store, "1e-400") == "1E-400"
    assert value(store, "1e-400 * 1e400") == "1"


def test_precision_is_34_digits(store):
    assert value(store, "1 / 3") == "0." + "3" * 34
    assert value(store, "sqrt(2)").startswith("1.414213562373095048801688724209698")


def test_places_rounds_half_up_and_is_recorded(store):
    res = calculate(store, "10 / 3", places=2)
    assert res.data["value"] == "3.33"
    assert res.data["expression"] == "round(10 / 3, 2)"
    assert value(store, "0.125", places=2) == "0.13"


def test_evidence_resolves_to_expression_and_value(store):
    res = calculate(store, " 0.1 + 0.2 ")
    (eid,) = res.evidence_ids
    assert eid.startswith("calc:")
    assert res.content == f"evidence: {eid}\n0.1 + 0.2 = 0.3"
    ev = store.resolve(eid)
    assert ev.text == "0.1 + 0.2 = 0.3" and ev.data == {"expression": "0.1 + 0.2", "value": "0.3"}


@pytest.mark.parametrize(
    "expression",
    [
        "x + 1",
        "(1).real",
        "__import__('os').system('true')",
        "2 ** 1000",
        "10 ** 10 ** 10",
        "2 ** 0.5",
        "[1, 2][0]",
        "[1, 2]",
        "sum(x for x in [1, 2])",
        "lambda: 1",
        "'1' + '2'",
        "True + 1",
        "pow(2, 3)",
        "math.sqrt(4)",
        "1 < 2",
        "~1",
        "round(1.5, digits=1)",
        "sqrt(-1)",
        "mean([])",
        "1e1000000",
        "1e-1000000",
        "round(1, 10**100)",
        "1 +",
        "",
    ],
)
def test_rejected_expressions(store, expression):
    res = calculate(store, expression)
    assert res.error and res.content == f"error: {res.error}"
    assert res.evidence_ids == []


@pytest.mark.parametrize("expression", ["1 / 0", "1 // 0", "1 % 0", "0 / 0", "0 ** -1", "mean([1]) / (2 - 2)"])
def test_division_by_zero_is_an_error_result(store, expression):
    res = calculate(store, expression)
    assert res.error == "division by zero"


def test_huge_hex_literal_is_exact_and_never_raises(store):
    hex_lit = "0x" + "f" * 5000  # more than 4300 decimal digits
    res = calculate(store, hex_lit)
    assert res.error is None and Decimal(res.data["value"]) == Decimal(int(hex_lit, 16))
    assert value(store, f"{hex_lit} - {hex_lit}") == "0"


@pytest.mark.parametrize("expression", ["1" + "+1" * 5000, "-" * 5000 + "1", "(" * 500 + "1" + ")" * 500])
def test_deep_nesting_is_an_error_result(store, expression):
    assert calculate(store, expression).error


def test_bad_places_is_an_error_result(store):
    assert calculate(store, "1", places="2").error
    assert calculate(store, "1", places=True).error
