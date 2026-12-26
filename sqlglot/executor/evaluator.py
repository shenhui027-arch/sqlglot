"""Bind SQL expressions to row readers and the executor's registered functions."""

from __future__ import annotations

import typing as t
from decimal import Decimal

from sqlglot import exp
from sqlglot.errors import ExecuteError

if t.TYPE_CHECKING:
    from sqlglot.generators.python import PythonGenerator

    Reader = t.Callable[[dict, tuple], t.Any]


class CompiledExpression:
    """Build a row evaluator once, without treating SQL or column names as Python code."""

    def __init__(self, expression: exp.Expr, functions: dict, generator: PythonGenerator):
        self._read = _bind(expression, functions, generator, ())

    def evaluate(self, scope: dict) -> t.Any:
        return self._read(scope, ())


def _call(functions: dict, name: str, *args: Reader) -> Reader:
    func = functions.get(name)
    if not callable(func):
        raise ExecuteError(f"Unsupported function: {name}")

    # Avoid building an argument list per row for the common unary and binary cases.
    if len(args) == 1:
        arg = args[0]
        return lambda scope, values: func(arg(scope, values))
    if len(args) == 2:
        left, right = args
        return lambda scope, values: func(left(scope, values), right(scope, values))
    return lambda scope, values: func(*(arg(scope, values) for arg in args))


def _constant(value: t.Any) -> Reader:
    return lambda scope, values: value


def _bind(
    node: exp.Expr | None,
    functions: dict,
    generator: PythonGenerator,
    parameters: tuple[str, ...],
) -> Reader:
    def bind(child: exp.Expr | None) -> Reader:
        return _bind(child, functions, generator, parameters)

    if node is None or isinstance(node, exp.Null):
        return _constant(None)
    if isinstance(node, (exp.Alias, exp.Paren)):
        return bind(node.this)
    if isinstance(node, (exp.Literal, exp.Boolean)):
        value = node.to_py()
        return _constant(float(value) if isinstance(value, Decimal) else value)
    if isinstance(node, exp.Star):
        return _constant(1)
    if isinstance(node, (exp.Column, exp.Identifier, exp.Var)):
        name = node.name
        table = node.table if isinstance(node, exp.Column) else None
        if not table and name.lower() in parameters:
            index = parameters.index(name.lower())
            return lambda scope, values: values[index]
        if isinstance(node, exp.Column):
            table = table or None
            return lambda scope, values: scope[table][name]
        if isinstance(node, exp.Var) and node.args.get("executor_scope"):
            return lambda scope, values: scope
        return _constant(name)
    if isinstance(node, exp.Lambda):
        names = tuple(item.name.lower() for item in node.expressions)
        body = _bind(node.this, functions, generator, names + parameters)
        return lambda scope, values: lambda *args: body(scope, args + values)
    if isinstance(node, (exp.And, exp.Or)):
        lhs, rhs = bind(node.left), bind(node.right)
        combine = functions[node.key.upper()]
        return lambda scope, values: combine(lambda: lhs(scope, values), lambda: rhs(scope, values))
    if isinstance(node, exp.Case):
        operand = bind(node.this) if node.this is not None else None
        branches = [(bind(i.this), bind(i.args["true"])) for i in node.args["ifs"]]
        default = bind(node.args.get("default"))

        def case(scope: dict, values: tuple) -> t.Any:
            subject = operand(scope, values) if operand else None
            for condition, result in branches:
                test = condition(scope, values)
                if operand:
                    test = test is not None and subject == test
                if test:
                    return result(scope, values)
            return default(scope, values)

        return case
    if isinstance(node, exp.Is):
        left, right = bind(node.this), bind(node.expression)
        negate = bool(node.args.get("negate"))
        if isinstance(node.this, exp.Literal):
            return lambda s, v: (left(s, v) == right(s, v)) != negate
        return lambda s, v: (left(s, v) is right(s, v)) != negate
    if isinstance(node, exp.Neg):
        child = bind(node.this)
        return lambda s, v: -x if (x := child(s, v)) is not None else None
    if isinstance(node, exp.Cast):
        return _call(functions, "CAST", bind(node.this), _constant(node.args["to"].this))
    if isinstance(node, exp.Ordered):
        return _call(
            functions,
            "ORDERED",
            bind(node.this),
            _constant(bool(node.args.get("desc"))),
            _constant(bool(node.args.get("nulls_first"))),
        )
    if isinstance(node, exp.Distinct):
        parts = [bind(e) for e in node.expressions]
        rows = parts[0] if len(parts) == 1 else _call(functions, "ZIPNOTNULL", *parts)
        return lambda s, v: set(rows(s, v))
    if isinstance(node, (exp.Array, exp.Tuple)):
        items = [bind(e) for e in node.expressions]
        if isinstance(node, exp.Tuple):
            return lambda s, v: tuple(item(s, v) for item in items)
        return lambda s, v: [item(s, v) for item in items]
    if isinstance(node, exp.Bracket):
        base = bind(node.this)
        indices = [bind(e) for e in generator.bracket_offset_expressions(node)]
        if len(indices) == 1:
            key = indices[0]
            return lambda s, v: base(s, v)[key(s, v)]
        return lambda s, v: base(s, v)[tuple(i(s, v) for i in indices)]
    if isinstance(node, exp.Slice):
        start, end, step = bind(node.this), bind(node.expression), bind(node.args.get("step"))
        return lambda s, v: slice(start(s, v), end(s, v), step(s, v))
    if isinstance(node, exp.JSONPath):
        return _constant([str(part.this) for part in node.expressions[1:]])
    if isinstance(node, exp.Interval):
        if node.unit is None:
            raise ExecuteError("INTERVAL requires a unit")
        return _call(functions, "INTERVAL", bind(node.this), _constant(node.unit.name))
    if isinstance(node, exp.Extract):
        return _call(functions, "EXTRACT", _constant(node.name.lower()), bind(node.expression))
    if isinstance(node, exp.Div):
        divisor = bind(node.expression)
        denominator = (lambda s, v: divisor(s, v) or None) if node.args.get("safe") else divisor
        quotient = _call(functions, "DIV", bind(node.this), denominator)
        if node.args.get("typed") and not (
            node.this.is_type(*exp.DataType.REAL_TYPES)
            or node.expression.is_type(*exp.DataType.REAL_TYPES)
        ):
            return _call(functions, "INT", quotient)
        return quotient
    if isinstance(node, exp.Anonymous):
        return _call(functions, node.name.upper(), *(bind(e) for e in node.expressions))
    if isinstance(node, (exp.Binary, exp.Func, exp.Between, exp.In, exp.Not)):
        key_name = node.key.upper()
        if isinstance(node, (exp.DPipe, exp.Concat)):
            if isinstance(node, exp.DPipe) and (
                node.this.is_type(exp.DType.ARRAY) or node.expression.is_type(exp.DType.ARRAY)
            ):
                key_name = "ARRAYCONCAT"
            else:
                key_name = "SAFECONCAT" if node.args.get("safe") else "CONCAT"
        result = _call(functions, key_name, *(bind(e) for e in node.iter_expressions()))
        if isinstance(node, (exp.Like, exp.ILike)) and node.args.get("negate"):
            return _call(functions, "NOT", result)
        return result

    raise ExecuteError(f"Unsupported expression: {node.key}")
