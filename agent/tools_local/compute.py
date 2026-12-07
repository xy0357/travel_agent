"""无网络、无副作用的本地算术工具。"""

import ast
import operator

from agent.tools_local.base import native_tool

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


class UnsafeExpression(ValueError):
    pass


def _eval(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeExpression("只允许数字常量")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left = _eval(node.left)
        right = _eval(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 100 or abs(left) > 1e6:
                raise UnsafeExpression("幂运算超出允许范围")
            try:
                result = _OPS[ast.Pow](left, right)
            except OverflowError as error:
                raise UnsafeExpression("幂运算结果溢出") from error
            if isinstance(result, complex):
                raise UnsafeExpression("不支持复数运算结果")
            return result
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise UnsafeExpression(f"不允许的语法：{type(node).__name__}")

@native_tool(
    name="calculate",
    description=(
        "计算一个算术表达式的值。当需要做加减乘除、百分比、总价汇总时使用；"
        "不要用它做单位换算或日期推算。"
        "返回 JSON：{expression: str, result: number}。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "仅含数字、+ - * / ( ) 与小数点的表达式，如 (120+35)*2",
            }
        },
        "required": ["expression"],
        "additionalProperties": False,
    },
    category="compute",
)
async def calculate(expression: str) -> dict:
    if len(expression) > 500:
        raise UnsafeExpression("表达式过长")
    tree = ast.parse(expression, mode="eval")
    return {"expression": expression, "result": _eval(tree.body)}
