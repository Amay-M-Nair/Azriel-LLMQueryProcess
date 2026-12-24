"""Arithmetic, worked out here rather than by the model.

No `eval()`: an expression is parsed to a syntax tree and walked with a whitelist of node types, so a typed question
never reaches a name, an attribute or a call.
"""

import ast
import operator
import re
from decimal import Decimal

# Only these survive the walk. Anything else raises.
BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Guards against a question that parses but should not be computed here.
MAX_EXPONENT = 1000

PHRASES = [
    # "25% of 800": the commonest one asked in words, with no operator at all.
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent(?:age)?)\s+of\b"), r"(\1/100)*"),
    (re.compile(r"\bplus\b|\badd(?:ed to)?\b"), "+"),
    (re.compile(r"\bminus\b|\bless\b|\bsubtract(?:ed from)?\b"), "-"),
    (re.compile(r"\btimes\b|\bmultiplied by\b|\bmultiply by\b"), "*"),
    (re.compile(r"\bdivided by\b|\bover\b"), "/"),
    (re.compile(r"\bto the power of\b|\braised to\b|\^"), "**"),
    (re.compile(r"\bsquared\b"), "**2"),
    (re.compile(r"\bcubed\b"), "**3"),
]

# Wording around the sum that carries no arithmetic.
NOISE = re.compile(
    r"^\s*(?:what(?:'s| is)?|whats|how much is|calculate|compute|work out|"
    r"tell me|please|can you)\b[\s:,]*",
    re.IGNORECASE,
)

# What an expression may consist of once the words are gone.
EXPRESSION_ONLY = re.compile(r"^[\d\s+\-*/%().]+$")


class NotArithmetic(ValueError):
    """The text is not something this module should be answering."""


def to_expression(text: str) -> str:
    """A question as a bare arithmetic expression, or NotArithmetic. It raises rather than guesses: a false positive
    would answer a real question with a number."""
    working = NOISE.sub("", (text or "").strip())
    working = working.rstrip("?.! ").strip()
    working = working.replace("×", "*").replace("÷", "/").replace("−", "-")
    # Thousands separators, but only between digits - not the comma in a list.
    working = re.sub(r"(?<=\d),(?=\d{3}\b)", "", working)
    working = working.lower()

    for pattern, replacement in PHRASES:
        working = pattern.sub(replacement, working)

    # A bare "x" between numbers means multiply; elsewhere it is a variable.
    working = re.sub(r"(?<=[\d\s)])x(?=[\s(\d])", "*", working)
    working = working.strip()

    if not working or not EXPRESSION_ONLY.match(working):
        raise NotArithmetic(f"not an arithmetic expression: {text!r}")
    if not re.search(r"\d", working):
        raise NotArithmetic("no numbers to work with")
    if not re.search(r"[+\-*/%]", working):
        raise NotArithmetic("no operator")
    if re.search(r"\d\s+\d", working):
        # "room 12 30"
        raise NotArithmetic("two numbers with no operator between them")

    return re.sub(r"\s+", "", working)


def _evaluate(node):
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise NotArithmetic(f"unsupported value: {node.value!r}")
        return node.value

    if isinstance(node, ast.UnaryOp):
        handler = UNARY_OPERATORS.get(type(node.op))
        if handler is None:
            raise NotArithmetic(f"unsupported operator: {type(node.op).__name__}")
        return handler(_evaluate(node.operand))

    if isinstance(node, ast.BinOp):
        handler = BINARY_OPERATORS.get(type(node.op))
        if handler is None:
            raise NotArithmetic(f"unsupported operator: {type(node.op).__name__}")
        left, right = _evaluate(node.left), _evaluate(node.right)

        # Without this, 9**9**9 hangs the app.
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise NotArithmetic("exponent too large")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise NotArithmetic("division by zero")
        return handler(left, right)

    raise NotArithmetic(f"unsupported syntax: {type(node).__name__}")


def looks_arithmetic(text: str) -> bool:
    """True when this question is a sum, and can be answered without a model."""
    try:
        to_expression(text)
    except NotArithmetic:
        return False
    return True


def calculate(text: str) -> tuple[str, float]:
    """(expression, result), or raises. The expression comes back so the reader can see what was computed."""
    expression = to_expression(text)
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise NotArithmetic(f"could not parse {expression!r}") from exc

    result = _evaluate(tree)
    if isinstance(result, complex) or result != result or result in (float("inf"), float("-inf")):
        raise NotArithmetic("the result is not a finite number")
    return expression, result


def format_result(value: float) -> str:
    """Render a number the way someone would write it."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, int):
        return f"{value:,}"
    return f"{round(value, 10):,}".rstrip("0").rstrip(".")


def answer(text: str) -> str:
    """The full response for a calculation, ready to show."""
    expression, value = calculate(text)
    return f"{expression} = **{format_result(value)}**"


# --- Figures from filings (ROADMAP 6.1) ----------------------------------------
# The split route (`backend.decompose`) works out what a question asks for here, never in the model.

#: How a filing scales its figures ("in millions").
SCALES = {"units": 1, "thousands": 1_000, "millions": 1_000_000, "billions": 1_000_000_000}

#: What each operation works out, from inputs (a, b) in the order the plan gives them.
OPERATIONS = {
    "q4":         "the fourth quarter: the full year less the first nine months",
    "difference": "the change: the later figure less the earlier",
    "growth":     "the growth rate: the change as a percentage of the earlier figure",
    "share":      "a share or margin: the first figure as a percentage of the second",
}


class CannotWorkOut(ValueError):
    """The figures read do not allow the calculation (missing, or in different units)."""


def _plain(value: float, scale: str) -> float:
    return value * SCALES[scale]


def _step(value: float, scale: str, places: int | None) -> float:
    """The place a figure is given to: 9.5 billions to 100,000,000, 9,529 millions to 1,000,000. `places` is how many
    decimals the filing prints ("$94.0 billion" is read as the number 94)."""
    shown = -Decimal(repr(float(value))).normalize().as_tuple().exponent
    return SCALES[scale] * 10.0 ** -max(shown, places or 0, 0)


def work_out(operation: str, a: tuple[float, str, str], b: tuple[float, str, str],
             places: tuple[int | None, int | None] = (None, None)) -> tuple[float, str, str]:
    """`operation` on two figures, each (value, unit, scale) as the filing prints it: (result, unit, scale), in the
    first figure's unit and scale, or a percentage. `places` is the decimals each is printed with, where known.

    Raises CannotWorkOut when the units differ, the divisor is zero, or the figures are too rounded to show the change.
    """
    if operation not in OPERATIONS:
        raise CannotWorkOut(f"unknown operation {operation!r}")
    (va, ua, sa), (vb, ub, sb) = a, b
    if ua != ub:
        raise CannotWorkOut(f"the figures are in different units ({ua}, {ub})")
    if sa not in SCALES or sb not in SCALES:
        raise CannotWorkOut("a figure has no known scale")
    pa, pb = _plain(va, sa), _plain(vb, sb)
    change = pa - pb
    # Without the printed decimals, two figures in one scale are left as they are: 4.9 may be 4.90.
    if sa != sb or (sa != "units" and None not in places):
        # "$9.5 billion" beside "$12,299 million": the result is only good to 100 million.
        step = max(_step(va, sa, places[0]), _step(vb, sb, places[1]))
        rounded = round(change / step) * step
        if change and not rounded and operation != "share":
            raise CannotWorkOut("the figures are rounded too far to show the change between them")
        change = rounded
    if operation in ("q4", "difference"):
        return change / SCALES[sa], ua, sa
    if pb == 0:
        raise CannotWorkOut("division by zero")
    if operation == "growth":
        return (pa - pb) / abs(pb) * 100, "percent", "units"
    return pa / pb * 100, "percent", "units"


def written(value: float, unit: str, scale: str) -> str:
    """A worked figure as a reader would write it: "114,477 million USD", "4.7%"."""
    if unit == "percent":
        return f"{value:,.1f}%"
    if value == int(value):
        number = f"{int(value):,}"
    else:
        number = f"{value:,.2f}".rstrip("0").rstrip(".")
    words = "" if scale == "units" else f" {scale.removesuffix('s')}"     # "millions" -> "million"
    return f"{number}{words} {unit}"
