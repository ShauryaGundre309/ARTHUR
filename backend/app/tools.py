
"""A.R.T.H.U.R. — Controlled tool registry.

Only explicitly registered tools can be executed through this module.
"""

import ast
import operator
from typing import Any, Callable


# Allowed arithmetic operations. No eval() or arbitrary Python execution.
_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

MAX_EXPRESSION_LENGTH = 200
MAX_ABSOLUTE_VALUE = 10**100
MAX_EXPONENT = 100


def _evaluate_node(node: ast.AST) -> int | float:
    """Evaluate a strictly limited arithmetic expression."""

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(
            node.value, (int, float)
        ):
            raise ValueError("Only numeric values are allowed.")
        result = node.value

    elif isinstance(node, ast.BinOp):
        operation = _BINARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ValueError("This arithmetic operator is not allowed.")

        left = _evaluate_node(node.left)
        right = _evaluate_node(node.right)

        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise ValueError("Exponent is too large.")
            if abs(left) > 10**6 and right > 1:
                raise ValueError("Power operation is too large.")

        result = operation(left, right)

    elif isinstance(node, ast.UnaryOp):
        operation = _UNARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ValueError("This unary operator is not allowed.")
        result = operation(_evaluate_node(node.operand))

    else:
        raise ValueError("Expression contains unsupported syntax.")

    if not isinstance(result, (int, float)) or isinstance(result, bool):
        raise ValueError("Invalid numeric result.")

    if abs(result) > MAX_ABSOLUTE_VALUE:
        raise ValueError("Result is too large.")

    return result


def calculate(expression: str) -> dict[str, Any]:
    """Safely calculate a basic arithmetic expression."""

    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Provide a non-empty arithmetic expression.")

    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError("Expression is too long.")

    try:
        syntax_tree = ast.parse(expression, mode="eval")
        result = _evaluate_node(syntax_tree.body)
    except (SyntaxError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"Could not calculate expression: {exc}") from exc

    return {
        "expression": expression,
        "result": result,
    }


# Tools must be registered explicitly before they can be called.
ToolFunction = Callable[..., dict[str, Any]]

TOOLS: dict[str, ToolFunction] = {
    "calculator": calculate,
}


def list_tools() -> list[dict[str, str]]:
    """Return descriptions of the currently available tools."""

    return [
        {
            "name": "calculator",
            "description": (
                "Calculate basic arithmetic expressions using numbers, "
                "+, -, *, /, //, %, **, and parentheses."
            ),
        }
    ]


def execute_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Execute a registered tool with validated arguments."""

    if name not in TOOLS:
        raise ValueError(f"Unknown or unavailable tool: {name}")

    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be an object.")

    if name == "calculator":
        if set(arguments) != {"expression"}:
            raise ValueError(
                "Calculator requires exactly one argument: expression."
            )

    try:
        return TOOLS[name](**arguments)
    except TypeError as exc:
        raise ValueError("Invalid tool arguments.") from exc
