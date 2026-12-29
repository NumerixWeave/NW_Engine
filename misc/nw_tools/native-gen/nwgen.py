# Copyright 2026 Shmuel Osovski. Licensed under the Apache License,
# Version 2.0; see LICENSE.
"""Write the native bodies of the operations of taichi/nw/_native_table.py from their Python formulas.

    python3 nwgen.py            # exit status 1 if a committed output differs
    python3 nwgen.py --write    # rewrite the outputs
    python3 nwgen.py --body OP  # print one body and its register estimate
    python3 nwgen.py --evaluate OP IN.npz OUT.npz [OP IN.npz OUT.npz ...]
                                # values and term magnitudes (needs NumPy)

The formula of an operation is the function its row names. It is executed
here, with ``native=False``, on symbolic operands: the modules of
``taichi.nw`` are the real files, and the few names of ``taichi.lang`` that a
formula written with the helpers of ``taichi.nw.tensors`` uses are replaced by
recorders. The result is an expression graph, written as C++ with one
operation per statement and a branch for an ``if`` with enough work. Needs only the Python standard library.
"""

import argparse
import ast
import heapq
import importlib
import importlib.machinery
import importlib.util
import inspect
import itertools
import pathlib
import re
import sys
import textwrap
import types

PUBLIC = pathlib.Path(__file__).resolve().parents[3]
PACKAGE = PUBLIC / "python" / "taichi" / "nw"
BODIES = PUBLIC / "taichi" / "runtime" / "llvm" / "runtime_module" / "nw_generated"
ROWS = PUBLIC / "taichi" / "inc" / "nw_generated_ops.inc.h"
RANGE = {"i32": (-(2**31), 2**31 - 1), "i64": (-(2**63), 2**63 - 1)}
WIDTH = {"f32": "i32", "f64": "i64"}
EXPONENT = {"f32": ("i32", 0x7F800000), "f64": ("i64", 0x7FF0000000000000)}
QUIET_NAN = {"f32": ("i32", 0x7FC00000), "f64": ("i64", 0x7FF8000000000000)}
FLOATS, INTS, BOOL = ("f32", "f64"), ("i32", "i64"), "bool"
ARITHMETIC = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
COMPARISON = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!="}
# Functions of ti.lang.ops with a writing rule, and the helper of nw_tensor_ops.h that a body
# calls for each. The helper is the function the Taichi code generator calls for the inline
# form on the same backend; the comment of the helpers says where the two forms return the
# same bits and where they do not.
FUNCTIONS = {"sqrt": "nw_sqrt", "abs": "nw_fabs", "log": "nw_log", "max": "nw_fmax", "min": "nw_fmin",
             "exp": "nw_exp", "sin": "nw_sin", "cos": "nw_cos", "acos": "nw_acos", "pow": "nw_pow"}

# Test data of an operand (see _native_table.py).
KINDS = ("near_identity", "normal", "positive", "fraction", "near_tetrahedron", "tolerance", "symmetric")


# Integer operations recorded on the bit pattern of a value (a power of two made or read by its
# exponent). An int that is not made from a bit pattern is a status and has no arithmetic.
BITS = {"bit_and": "&", "shr": ">>", "add": "+", "sub": "-"}


class Unrecordable(Exception):
    """The formula does something a recording cannot follow."""


class Inserted(Exception):
    """Raised by the recorder of ``_native.insert``: the operation asked for and its operands."""


# ---- recording ----


class Node:
    """One value of the expression graph. Equal operations on equal operands are one node."""

    table = {}

    def __init__(self, op, dtype, args, value):
        self.op, self.dtype, self.args, self.value = op, dtype, args, value
        self.order = len(Node.table)
        # The place of the value in the order of the formula, and for a selection the run-time
        # ``if`` of a ti.func it was recorded from.
        self.rank, self.branch = self.order, None
        self.tree = None

    def is_tensor(self):
        return False

    def element_type(self):
        return self.dtype

    def __bool__(self):
        raise Unrecordable("the formula branches on a value of its operands")

    __hash__ = object.__hash__
    __add__ = lambda a, b: binary("add", a, b)
    __radd__ = lambda a, b: binary("add", b, a)
    __sub__ = lambda a, b: binary("sub", a, b)
    __rsub__ = lambda a, b: binary("sub", b, a)
    __mul__ = lambda a, b: binary("mul", a, b)
    __rmul__ = lambda a, b: binary("mul", b, a)
    __truediv__ = lambda a, b: binary("div", a, b)
    __rtruediv__ = lambda a, b: binary("div", b, a)
    __neg__ = lambda a: node("neg", a.dtype, a)
    __lt__ = lambda a, b: binary("lt", a, b)
    __le__ = lambda a, b: binary("le", a, b)
    __gt__ = lambda a, b: binary("gt", a, b)
    __ge__ = lambda a, b: binary("ge", a, b)
    __eq__ = lambda a, b: binary("eq", a, b)
    __ne__ = lambda a, b: binary("ne", a, b)
    __and__ = lambda a, b: binary("and", a, b)
    __or__ = lambda a, b: binary("or", a, b)
    __rshift__ = lambda a, b: shift_right(a, b)


def node(op, dtype, *args, value=None):
    key = (op, dtype, tuple(id(a) for a in args), value.hex() if isinstance(value, float) else value)
    if key not in Node.table:
        Node.table[key] = Node(op, dtype, args, value)
    return Node.table[key]


def const(value, dtype):
    """A typed literal, under the rules of Taichi: a finite float of a float type or an int in the
    range of an integer type."""
    if isinstance(value, float) and dtype in FLOATS:
        if value != value or value in (float("inf"), float("-inf")):
            raise Unrecordable(f"a literal {value}")
        return node("const", dtype, value=value)
    if isinstance(value, int) and not isinstance(value, bool) and dtype in RANGE:
        if not RANGE[dtype][0] <= value <= RANGE[dtype][1]:
            raise Unrecordable(f"the literal {value} is outside the range of {dtype}")
        return node("const", dtype, value=value)
    raise Unrecordable(f"a literal {value!r} of type {type(value).__name__} annotated as {dtype}")


def lift(value, like):
    """A Python number beside a recorded value, as Taichi types it: an int is an i32 literal,
    converted to the type of the value. Refused unless that conversion is exact in f32."""
    if isinstance(value, Node):
        return value
    if isinstance(value, bool) or not isinstance(value, int):
        raise Unrecordable(f"a Python {type(value).__name__} meets a recorded value; give it the operand's type")
    if like.dtype not in FLOATS:
        return const(value, like.dtype)
    if not RANGE["i32"][0] <= value <= RANGE["i32"][1] or abs(value) > 2**24:
        raise Unrecordable(f"the int {value} beside a value of {like.dtype} is not exact in f32 or not an i32")
    return node("const", like.dtype, value=float(value))


def is_bits(n):
    """Whether ``n`` is an integer made from the bit pattern of a value."""
    return n.dtype in INTS and (n.op in BITS or n.op in ("bit_cast", "max", "min"))


def nonfinite_set(values):
    return node("nonfinite", BOOL, *sorted(set(values), key=lambda n: n.order))


def binary(op, a, b):
    if isinstance(b, Tensor):
        # A scalar and a tensor: the tensor's entrywise rule.
        return NotImplemented if op not in ARITHMETIC else b.entrywise(op, a, True)
    if not isinstance(a, Node):
        a = lift(a, b)
    b = lift(b, a)
    if a.dtype != b.dtype:
        raise Unrecordable(f"{op} of {a.dtype} and {b.dtype}")
    if op in ("add", "sub") and (is_bits(a) or is_bits(b)):
        return node(op, a.dtype, a, b)
    if op in ARITHMETIC:
        if a.dtype not in FLOATS:
            raise Unrecordable(f"{op} of {a.dtype}: only f32 and f64 arithmetic is recorded")
        # Taichi removes x + 0, 0 + x and x - 0 when it simplifies, also without fast math; IEEE
        # gives +0 for -0 + 0. The two forms would differ in the sign of a zero. It keeps 0 - x.
        if op in ("add", "sub") and any(x.op == "const" and x.value == 0 for x in ((a, b) if op == "add" else (b,))):
            raise Unrecordable("an addition or subtraction of a literal zero")
        return node(op, a.dtype, a, b)
    if op in COMPARISON:
        # (bits & exponent mask) == exponent mask: the value is infinite or NaN.
        if op == "eq" and a.op == "bit_and" and b.op == "const" and a.args[1] is b and a.args[0].op == "bit_cast":
            x = a.args[0].args[0]
            if x.dtype in FLOATS and EXPONENT[x.dtype] == (b.dtype, b.value):
                return nonfinite_set([x])
        return node(op, BOOL, a, b)
    if a.dtype != BOOL:
        raise Unrecordable(f"{op} of {a.dtype}")
    # Tests for non-finite values that are ORed become one test of all their values.
    if op == "or" and a.op == b.op == "nonfinite":
        return nonfinite_set(a.args + b.args)
    return node(op, BOOL, a, b)


class Tensor:
    def __init__(self, shape, dtype, entries):
        self.shape, self.dtype, self.entries = tuple(shape), dtype, list(entries)

    def __bool__(self):
        raise Unrecordable("the formula branches on a tensor of its operands")

    def is_tensor(self):
        return True

    def get_shape(self):
        return self.shape

    def element_type(self):
        return self.dtype

    def __getitem__(self, index):
        return subscript(None, self, *(index if isinstance(index, tuple) else (index,)))

    def entrywise(self, op, other, swapped=False):
        """Arithmetic with a tensor of the same shape or with a scalar, entry by entry, as
        Taichi does for ``+``, ``-``, ``*`` and ``/`` of a matrix."""
        if isinstance(other, Tensor):
            if other.shape != self.shape:
                raise Unrecordable(f"{op} of tensors of shapes {self.shape} and {other.shape}")
            others = other.entries
        else:
            others = [other] * len(self.entries)
        pairs = zip(others, self.entries) if swapped else zip(self.entries, others)
        return Tensor(self.shape, self.dtype, [binary(op, a, b) for a, b in pairs])

    __add__ = lambda a, b: a.entrywise("add", b)
    __radd__ = lambda a, b: a.entrywise("add", b, True)
    __sub__ = lambda a, b: a.entrywise("sub", b)
    __rsub__ = lambda a, b: a.entrywise("sub", b, True)
    __mul__ = lambda a, b: a.entrywise("mul", b)
    __rmul__ = lambda a, b: a.entrywise("mul", b, True)
    __truediv__ = lambda a, b: a.entrywise("div", b)
    __rtruediv__ = lambda a, b: a.entrywise("div", b, True)
    __neg__ = lambda a: Tensor(a.shape, a.dtype, [-entry for entry in a.entries])


def expr(value, dtype=None):
    if isinstance(value, (Node, Tensor)):
        return value
    if dtype is None:
        raise Unrecordable("a constant without a type")
    return const(value, dtype)


def subscript(_, value, *indices):
    flat = 0
    for extent, index in zip(value.shape, indices, strict=True):
        flat = flat * extent + range(extent)[index]
    return value.entries[flat]


def make_matrix(rows, dt=None):
    rows = [list(row) if isinstance(row, (list, tuple)) else row for row in rows]
    nested = [isinstance(row, list) for row in rows]
    if not rows or any(nested) != all(nested) or (all(nested) and len({len(row) for row in rows}) != 1):
        raise Unrecordable("a matrix with no rows, or with rows of different lengths")
    entries = [entry for row in rows for entry in row] if all(nested) else rows
    # A Python float is a constant of the matrix type, as Taichi makes it.
    entries = [const(entry, dt) if isinstance(entry, float) and dt in FLOATS else entry for entry in entries]
    if not entries or any(not isinstance(entry, Node) or entry.dtype != dt for entry in entries):
        raise Unrecordable(f"a matrix entry that is not a recorded value of the matrix type {dt}")
    return Tensor((len(rows), len(rows[0])) if all(nested) else (len(rows),), dt, entries)


def select(condition, a, b):
    if not isinstance(a, Node):
        a = lift(a, b)
    b = lift(b, a)
    if condition.dtype != BOOL or a.dtype != b.dtype:
        raise Unrecordable("select of mixed types")
    return node("select", a.dtype, condition, a, b)


def bit_cast(value, dtype):
    if not isinstance(value, Node) or (WIDTH.get(value.dtype) != dtype and WIDTH.get(dtype) != value.dtype):
        raise Unrecordable(f"a bit cast to {dtype} of something that is not a value of the same width")
    if value.op == "const" and dtype in FLOATS and QUIET_NAN[dtype] == (value.dtype, value.value):
        return node("quiet_nan", dtype)
    return node("bit_cast", dtype, value)


def bit_and(a, b):
    if not isinstance(a, Node) or not isinstance(b, Node) or a.dtype != b.dtype or a.dtype not in RANGE:
        raise Unrecordable("a bitwise AND of anything but two integers of one type")
    if not is_bits(a) and not is_bits(b):
        raise Unrecordable("a bitwise AND of two integers that are not bit patterns")
    return node("bit_and", a.dtype, a, b)


def shift_right(a, b):
    b = lift(b, a)
    if not is_bits(a) or b.op != "const" or a.dtype != b.dtype or not 0 <= b.value < (32 if a.dtype == "i32" else 64):
        raise Unrecordable("a shift of anything but a bit pattern by a literal within its width")
    return node("shr", a.dtype, a, b)


def function_of_one(op):
    def record(x):
        if not isinstance(x, Node) or x.dtype not in FLOATS:
            raise Unrecordable(f"{op} of something that is not a recorded f32 or f64 value")
        return node(op, x.dtype, x)

    return record


def power(base, exponent):
    """``ti.pow`` of two values of one float type. Taichi rewrites a power whose exponent is a
    constant 0, 1, 1/2 or whole number before it generates code (to 1, the base, a square
    root, products), so such a power is refused: write what it becomes."""
    if not isinstance(base, Node) or not isinstance(exponent, Node) or base.dtype != exponent.dtype:
        raise Unrecordable("pow of anything but two recorded values of one type")
    if base.dtype not in FLOATS:
        raise Unrecordable(f"pow of {base.dtype}: only f32 and f64 values are recorded")
    if exponent.op == "const" and (exponent.value == 0.5 or exponent.value == int(exponent.value)):
        raise Unrecordable(f"pow with the constant exponent {exponent.value}, which Taichi rewrites")
    return node("pow", base.dtype, base, exponent)


def extremum(op):
    """``ti.max`` and ``ti.min``: two or more arguments, folded from the left as Taichi does."""

    def record(*values):
        if len(values) < 2:
            raise Unrecordable(f"{op} of fewer than two values")
        total = values[0]
        for value in values[1:]:
            a = total if isinstance(total, Node) else lift(total, value)
            b = lift(value, a)
            if a.dtype != b.dtype or (a.dtype not in FLOATS and not (is_bits(a) or is_bits(b))):
                raise Unrecordable(f"{op} of {a.dtype} and {b.dtype}: only f32 and f64 values are recorded")
            total = node(op, a.dtype, a, b)
        return total

    return record


class Unset:
    """The value of a name that an ``if`` assigns and that had none before it. Such a name is
    local to the side that assigns it, as in Taichi, and has this value after the statement."""


class IfConversion(ast.NodeTransformer):
    """Rewrite of the ``if`` statements of a ``ti.func`` for a recording. Where the test is a
    recorded value both sides are executed and every name either side assigns becomes a
    selection by the test; where it is a Python value the statement runs as written."""

    def __init__(self, name):
        self.name, self.count = name, 0

    def refuse(self, what):
        raise Unrecordable(f"the ti.func {self.name} has {what}")

    def targets(self, statements, found):
        for statement in statements:
            for n in ast.walk(statement):
                if isinstance(n, (ast.Return, ast.Break, ast.Continue, ast.While, ast.Try, ast.With, ast.FunctionDef)):
                    self.refuse(f"a {type(n).__name__.lower()} inside an if")
                if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.For)):
                    for target in n.targets if isinstance(n, ast.Assign) else [n.target]:
                        for leaf in ast.walk(target):
                            if isinstance(leaf, (ast.Subscript, ast.Attribute, ast.Starred)):
                                self.refuse("an assignment to an entry or an attribute inside an if")
                            if isinstance(leaf, ast.Name) and leaf.id not in found and not leaf.id.startswith("__nw_"):
                                found.append(leaf.id)
                if isinstance(n, ast.NamedExpr):
                    self.refuse("an assignment expression inside an if")
                if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
                    # Its only effect would be a change of an argument (an entry put into a
                    # list), which no selection would undo on the side that is not taken.
                    self.refuse("a call as a statement inside an if")
        return found

    def visit_If(self, node):
        self.generic_visit(node)
        names = self.targets(node.body + node.orelse, [])
        self.count += 1
        test, before, then = (f"__nw_{kind}_{self.count}" for kind in ("test", "before", "then"))
        listed = "(" + "".join(name + ", " for name in names) + ")"
        quoted = repr(tuple(names))
        lines = [
            f"{test} = 0",
            f"if __nw_recorded({test}):",
            f"    {before} = __nw_values(locals(), {quoted})",
            "    pass",
            f"    {then} = __nw_values(locals(), {quoted})",
            *([f"    {listed} = __nw_restored({before})"] if names else []),
            "    pass",
            *([f"    {listed} = __nw_selected({test}, {then}, __nw_values(locals(), {quoted}), {quoted})"]
              if names else []),
            "else:",
            "    pass",
        ]
        block = ast.parse("\n".join(lines)).body
        block[0].value = node.test
        recorded = block[1]
        position = [k for k, statement in enumerate(recorded.body) if isinstance(statement, ast.Pass)]
        recorded.body[position[1]:position[1] + 1] = node.orelse or [ast.Pass()]
        recorded.body[position[0]:position[0] + 1] = node.body
        plain = ast.If(test=ast.Name(id=test, ctx=ast.Load()), body=node.body, orelse=node.orelse)
        recorded.orelse = [plain]
        return [ast.copy_location(statement, node) for statement in block]


def converted(function):
    """``function`` with its ``if`` statements rewritten by ``IfConversion``."""
    name = function.__name__
    if function.__closure__:
        raise Unrecordable(f"the ti.func {name} is defined inside a function")
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (OSError, TypeError) as error:
        raise Unrecordable(f"the source of the ti.func {name} cannot be read") from error
    definition = tree.body[0]
    definition.decorator_list = []
    for annotated in definition.args.args:
        annotated.annotation = None
    # A float literal that is an operand of arithmetic would be a local of the default float
    # type in the ti.func; here it would keep double precision. As an argument of a call (a
    # typed constant) it is what the function makes of it.
    inside_call = set()
    for n in ast.walk(definition):
        if isinstance(n, ast.Call):
            for argument in n.args + [keyword.value for keyword in n.keywords]:
                leaf = argument.operand if isinstance(argument, ast.UnaryOp) else argument
                inside_call.add(id(leaf))
    for n in ast.walk(definition):
        if isinstance(n, ast.Constant) and isinstance(n.value, float) and id(n) not in inside_call:
            raise Unrecordable(f"the ti.func {name} has a float literal outside a call; give it the type of its operand")
        if isinstance(n, (ast.While, ast.Global, ast.Nonlocal)):
            raise Unrecordable(f"the ti.func {name} has a {type(n).__name__.lower()} statement")
    tree = ast.fix_missing_locations(IfConversion(name).visit(tree))
    ast.increment_lineno(tree, function.__code__.co_firstlineno - 1)
    scope = {}
    exec(compile(tree, inspect.getsourcefile(function) or "<ti.func>", "exec"), function.__globals__, scope)  # pylint: disable=exec-used
    return scope[name]


def recorded_test(value):
    return isinstance(value, Node) and value.dtype == BOOL


def values_of(names, wanted):
    return {name: names.get(name, Unset) for name in wanted}


def restored(before):
    return tuple(before.values())


def selected(test, then, other, names):
    """Per name the selection by ``test`` between what the two sides of an if left in it. The
    selections this makes are marked as those of one ``if``."""
    known, branch = len(Node.table), object()
    chosen = _selected(test, then, other, names)
    for made in itertools.islice(reversed(Node.table.values()), len(Node.table) - known):
        if made.op == "select":
            made.branch = branch
    return chosen


def _selected(test, then, other, names):
    chosen = []
    for name in names:
        a, b = then[name], other[name]
        if a is Unset or b is Unset:
            chosen.append(Unset)
        elif isinstance(a, Tensor) and isinstance(b, Tensor) and a.shape == b.shape:
            chosen.append(Tensor(a.shape, a.dtype, [select(test, x, y) for x, y in zip(a.entries, b.entries)]))
        elif isinstance(a, Node) and isinstance(b, Node):
            chosen.append(select(test, a, b))
        elif a is b:
            chosen.append(a)
        else:
            raise Unrecordable(f"the name {name} is not a recorded value of one shape on both sides of an if")
    return tuple(chosen)


def func(function):
    """In place of ``ti.func``. A call while a formula is recorded runs the function as plain
    Python with every ``if`` on a recorded value turned into selections (``IfConversion``):
    both sides are recorded and the test chooses, which gives the values of the side Taichi
    would execute; ``Plan`` decides which are written as branches. An argument must be a recorded value or a compile-time one; a Python float
    would be rounded to a Taichi local, so it is refused."""
    cache = []

    def call(*args, **kwargs):
        for value in (*args, *kwargs.values()):
            if isinstance(value, float):
                raise Unrecordable(f"the ti.func {function.__name__} is given a Python float")
        if not cache:
            function.__globals__.update(
                __nw_recorded=recorded_test, __nw_values=values_of, __nw_restored=restored, __nw_selected=selected
            )
            cache.append(converted(function))
        return cache[0](*args, **kwargs)

    call.__name__ = function.__name__
    return call


def insert(op_name, inputs, public_name):
    raise Inserted(op_name, tuple(inputs))


class Missing:
    """A name of Taichi that has no recorder. A module may import it, decorate with it and
    call it while it is imported; a formula that reaches it while it is recorded is refused."""

    recording = False

    def __init__(self, name):
        self.__dict__["_name"] = name

    def __getattr__(self, attribute):
        if attribute.startswith("__"):
            raise AttributeError(attribute)
        return Missing(f"{self._name}.{attribute}")

    def __mro_entries__(self, bases):
        return (object,)

    def __instancecheck__(self, instance):
        return False

    # A formula that decides on such a name would be recorded with one side of the decision.
    def __bool__(self):
        if Missing.recording:
            raise Unrecordable(f"tests {self._name}, which has no recorder")
        return True

    def __eq__(self, other):
        if Missing.recording:
            raise Unrecordable(f"compares {self._name}, which has no recorder")
        return self is other

    def __hash__(self):
        if Missing.recording:
            raise Unrecordable(f"looks up {self._name}, which has no recorder")
        return id(self)

    def __subclasscheck__(self, subclass):
        return False

    def __call__(self, *args, **kwargs):
        if Missing.recording:
            raise Unrecordable(f"uses {self._name}, which has no recorder")
        if len(args) == 1 and not kwargs and callable(args[0]) and not isinstance(args[0], (type, Missing)):
            name, function = self._name, getattr(args[0], "__name__", "a function")

            def refuse(*args, **kwargs):
                raise Unrecordable(f"calls {function} decorated with {name}, which has no recorder")

            refuse.__name__ = function
            return refuse
        return Missing(f"{self._name}()")


class MissingModules:
    """Finder of the modules of ``taichi`` that have no recorders: every name in them is a
    ``Missing``, so the modules of ``taichi.nw`` import whatever they name."""

    # NumPy is used by the field operations of the package, never by a formula. It is
    # replaced too unless it is already imported (the evaluation imports it first), so that
    # recording needs the standard library and does not load NumPy.
    others = ()

    @staticmethod
    def find_spec(name, path=None, target=None):
        of_taichi = name.startswith("taichi.") and not name.startswith("taichi.nw")
        if of_taichi or name.split(".")[0] in MissingModules.others:
            return importlib.machinery.ModuleSpec(name, MissingModules, is_package=True)
        return None

    @staticmethod
    def create_module(spec):
        module = types.ModuleType(spec.name)
        module.__path__ = []
        module.__getattr__ = lambda attribute, name=spec.name: (
            Missing(f"{name}.{attribute}") if not attribute.startswith("__") else _no_attribute(attribute)
        )
        return module

    @staticmethod
    def exec_module(module):
        pass


def _no_attribute(attribute):
    raise AttributeError(attribute)


def install():
    """Put the recorders in place of Taichi, and the real directory of ``taichi.nw`` behind them."""
    if "taichi" in sys.modules:
        raise RuntimeError("nwgen records without Taichi; run it in a process that has not imported it")

    def module(name, **names):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__dict__.update(names)
        if not name.startswith("taichi.nw") or name == "taichi.nw._native":
            # A name without a recorder can be imported; a formula that uses it is refused.
            sys.modules[name].__getattr__ = lambda attribute, name=name: (
                Missing(f"{name}.{attribute}") if not attribute.startswith("__") else _no_attribute(attribute)
            )
        if "." in name:
            parent, _, leaf = name.rpartition(".")
            setattr(sys.modules[parent], leaf, sys.modules[name])
        return sys.modules[name]

    same = lambda value: value
    error = lambda name: type(name, (Unrecordable,), {})
    module("taichi", __path__=[], func=func, template=lambda: None)
    module("taichi.lang", __path__=[])
    module("taichi.lang.impl", expr_init=same, subscript=subscript, inside_kernel=lambda: True)
    functions = {op: function_of_one(op) for op in ("sqrt", "abs", "log", "exp", "sin", "cos", "acos")}
    functions.update({op: extremum(op) for op in ("max", "min")})
    module("taichi.lang.ops", select=select, bit_cast=bit_cast, bit_and=bit_and, pow=power, **functions)
    errors = {name: error(name) for name in ("TaichiSyntaxError", "TaichiTypeError")}
    module("taichi.lang.any_array", AnyArray=type("AnyArray", (), {}))
    module("taichi.lang.exception", **errors)
    module("taichi.lang.expr", Expr=expr)
    module("taichi.lang.kernel_impl", func=func)
    module("taichi.lang.matrix", MatrixType=type("MatrixType", (), {}), make_matrix=make_matrix)
    module("taichi.lang.util", cook_dtype=same, taichi_scope=same)
    names = ("f16", "f32", "f64", "i8", "i16", "i32", "i64", "u1", "u8", "u16", "u32", "u64")
    module("taichi.types", __path__=[])
    # A module, because the package also imports names from it.
    module("taichi.types.primitive_types", **{name: name for name in names})
    module("taichi.nw", __path__=[str(PACKAGE)])
    module("taichi.nw._native", use_native=lambda op, dtype, native, public: bool(native), insert=insert,
           NATIVE_ARCHS=("x64", "arm64", "cuda"))
    if "numpy" not in sys.modules:
        MissingModules.others = ("numpy",)
    sys.meta_path.insert(0, MissingModules)


def load_table():
    spec = importlib.util.spec_from_file_location("nw_native_table", PACKAGE / "_native_table.py")
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    for row in table.GENERATED:
        check_row(row)
    return table


def check_row(row):
    """Refuse a row the engine's type check or the writer would misread."""
    name = row["name"]
    words = [name] + [operand for operand, _, _ in row["inputs"]] + [result for result, _ in row["outputs"]]
    if any(not re.fullmatch(r"[A-Za-z_]\w*", word) for word in words) or len(set(words[1:])) != len(words) - 1:
        raise ValueError(f"{name}: operand and result names must be distinct identifiers")
    for _, signature, kind in row["inputs"]:
        # An i32 scalar operand is a status: zero in the regular test data.
        kinds = ("status",) if signature == "i" else KINDS
        if kind == "symmetric" and not re.fullmatch(r"f(\d+)x\1", signature):
            raise ValueError(f"{name}: test data symmetric is for a square matrix, not {signature!r}")
        if not re.fullmatch(r"i|f([1-9]\d*(x[1-9]\d*)?)?", signature) or kind not in kinds:
            raise ValueError(f"{name}: operand signature {signature!r} or test data {kind!r}")
    if row["inputs"][0][1] == "i":
        raise ValueError(f"{name}: the first operand is of the element type")
    if not row["outputs"] or any(not re.fullmatch(r"i|f([1-9]\d*(x[1-9]\d*)?)?", s) for _, s in row["outputs"]):
        raise ValueError(f"{name}: a result signature is not f, f<n>, f<n>x<m> or i")
    if any(len(choices) != 2 or choices[0] == choices[1] for _, choices in row["static"]) or len(row["static"]) > 8:
        raise ValueError(f"{name}: a compile-time keyword has two distinct values, and there are at most eight")
    keywords = [keyword for keyword, _ in tuple(row["static"]) + tuple(row.get("fixed", ()))]
    if len(set(keywords)) != len(keywords) or set(keywords) & {"native", *(operand for operand, _, _ in row["inputs"])}:
        raise ValueError(f"{name}: a keyword is named twice, is an operand or is native")
    if any(not isinstance(value, (str, bool, int)) for _, value in row.get("fixed", ())):
        raise ValueError(f"{name}: a fixed keyword is a str, a bool or an int")
    if row.get("fast_reference", "terms") not in ("terms", "operands"):
        raise ValueError(f"{name}: fast_reference is terms or operands")
    # Entries per operand of the element type: f -> 1, f3 -> 3, f3x3 -> 9.
    sizes = {}
    for operand, signature, _ in row["inputs"]:
        if signature != "i":
            sizes[operand] = 1
            for extent in filter(None, signature[1:].split("x")):
                sizes[operand] *= int(extent)
    for key in ("points", "precise_points"):
        for point in row.get(key, ()):
            for operand, values in point.items():
                values = values if isinstance(values, tuple) else (values,)
                if sizes.get(operand) != len(values) or any(not isinstance(value, float) for value in values):
                    raise ValueError(f"{name}: a point of {key} gives {operand!r} other than its entries as floats")
    if row.get("fast_unit") and row.get("fast_reference") != "operands":
        raise ValueError(f"{name}: fast_unit is for fast_reference operands")
    invariant = row.get("fast_invariant")
    if bool(invariant) != bool(row.get("fast_free")):
        raise ValueError(f"{name}: fast_invariant goes with fast_free, each needs the other")
    if invariant:
        needed = {"eigen": {"evals", "evecs"}, "singular": {"U", "s", "V"}, "exponential": {"out"}}
        if (
            len(invariant) != 2
            or invariant[0] not in needed
            or not needed[invariant[0]] <= {result for result, _ in row["outputs"]}
            or set(invariant[1]) != set(FLOATS)
            or any(not isinstance(bound, int) or bound <= 0 for bound in invariant[1].values())
        ):
            raise ValueError(f"{name}: fast_invariant is (eigen, singular or exponential, a bound per type) with the results of its kind")
    for key in ("zero_sign", "fast_free", "fast_unit"):
        if not set(row.get(key, ())) <= {result for result, signature in row["outputs"] if signature != "i"}:
            raise ValueError(f"{name}: {key} names a result that is not of the element type")
    if row.get("cpu", "inline") not in ("inline", "call"):
        raise ValueError(f"{name}: cpu is inline or call")
    if not set(row.get("folds", ())) <= {operand for operand, _, _ in row["inputs"]}:
        raise ValueError(f"{name}: folds names something that is not an operand")
    if not set(row["filled"]) <= {result for result, signature in row["outputs"] if signature != "i"}:
        raise ValueError(f"{name}: filled names a result that is not of the element type")


def formula_of(row):
    module, _, function = row["function"].partition(":")
    # The modules of the package import each other; they are imported in the order of the
    # package itself, in which every such import finds its module complete.
    for part in ("elements", "grid", "kinematics", "linalg", "solvers", "sparse", "spectral", "tensors"):
        importlib.import_module("taichi.nw." + part)
    return getattr(importlib.import_module(module), function)


def loads_of(table, row, dtype):
    """The symbolic operands of ``row``."""
    operands = []
    for index, (_, signature, _) in enumerate(row["inputs"]):
        shape = table.shape(signature)
        count = 1
        for extent in shape:
            count *= extent
        loads = [node("load", "i32" if signature == "i" else dtype, value=(index, k)) for k in range(count)]
        operands.append(Tensor(shape, dtype, loads) if shape else loads[0])
    return operands


def check_native_form(table, row):
    """Refuse a row whose function, called with ``native=True``, does not insert the operation of
    this row on the operands of this row in their order: its body would be the formula of one
    operation and run for another."""
    for dtype in FLOATS:
        for flags, static in enumerate(table.variants(row)):
            operands = loads_of(table, row, dtype)
            try:
                table.call(row, formula_of(row), operands, True, static)
            except Inserted as inserted:
                op_name, inputs = inserted.args
            except (Unrecordable, AttributeError, TypeError) as error:
                raise Unrecordable(f"{row['name']}: {error}") from error
            else:
                raise Unrecordable(f"{row['name']}: native=True inserts no native statement")
            if op_name != row["name"]:
                raise Unrecordable(f"{row['name']}: native=True inserts {op_name}")
            expected = operands + ([const(flags, "i32")] if row["static"] else [])
            if len(inputs) != len(expected) or any(not same_operand(a, b) for a, b in zip(inputs, expected)):
                raise Unrecordable(f"{row['name']}: native=True does not pass the operands of the row in their order")


def same_operand(a, b):
    if isinstance(a, Tensor) and isinstance(b, Tensor):
        return (
            a.shape == b.shape and a.dtype == b.dtype and len(a.entries) == len(b.entries)
            and all(x is y for x, y in zip(a.entries, b.entries))
        )
    return a is b


def record(table, row, dtype):
    """Outputs of the formula of ``row`` as flat lists of nodes, merged over its compile-time keywords."""
    formula, operands = formula_of(row), loads_of(table, row, dtype)
    recorded = []
    for static in table.variants(row):
        Missing.recording = True
        try:
            results = table.call(row, formula, operands, False, static)
        except (Unrecordable, AttributeError, TypeError) as error:
            raise Unrecordable(f"{row['name']}: {error}") from error
        finally:
            Missing.recording = False
        if len(results) != len(row["outputs"]):
            raise Unrecordable(
                f"{row['name']}: the formula returns {len(results)} results and the row names {len(row['outputs'])}"
            )
        flat = []
        for (name, signature), result in zip(row["outputs"], results):
            entries = result.entries if isinstance(result, Tensor) else [result]
            wanted = "i32" if signature == "i" else dtype
            shape = result.shape if isinstance(result, Tensor) else ()
            count = 1
            for extent in shape:
                count *= extent
            typed = all(isinstance(entry, Node) and entry.dtype == wanted for entry in entries)
            if shape != table.shape(signature) or len(entries) != count or not typed:
                raise Unrecordable(f"{row['name']}: output {name} is not {signature}")
            flat.append(entries)
        recorded.append(flat)
    # Variant v has bit b of the flags set when (v >> b) & 1: fold the highest bit last.
    for bit in range(len(row["static"])):
        memo = {}
        recorded = [
            [[merge(x, y, bit, memo) for x, y in zip(low, high)] for low, high in zip(recorded[v], recorded[v + 1])]
            for v in range(0, len(recorded), 2)
        ]
    return recorded[0]


def merge(a, b, bit, memo):
    """One graph for two values of a flag: shared where they agree, a choice by the flag where not."""
    if a is b:
        return a
    key = (id(a), id(b))
    if key not in memo:
        if a.args and (a.op, a.dtype, a.value, len(a.args)) == (b.op, b.dtype, b.value, len(b.args)):
            memo[key] = node(a.op, a.dtype, *[merge(x, y, bit, memo) for x, y in zip(a.args, b.args)], value=a.value)
        else:
            memo[key] = node("static", a.dtype, a, b, value=bit)
        made = memo[key]
        if made.order == len(Node.table) - 1 and made.rank == made.order:
            # The place of a merged value is that of the value for the first flag; a choice
            # follows both.
            made.rank = max(a.rank, b.rank) if made.op == "static" else a.rank
            made.branch = a.branch
    return memo[key]


# ---- decisions: statuses and the conditions of selections ----


def is_atom(n):
    """A condition that is computed, not derived: a non-finite test, a comparison of numbers, of
    bit patterns or of a status operand, a flag choice. A comparison of a status the formula
    computes is derived from the tests of that status."""
    if n.dtype != BOOL or n.op not in COMPARISON:
        return n.dtype == BOOL and n.op in ("nonfinite", "static")
    given = all(arg.op in ("load", "const") for arg in n.args) and any(arg.op == "load" for arg in n.args)
    return n.args[0].dtype in FLOATS or any(is_bits(arg) for arg in n.args) or (n.args[0].dtype == "i32" and given)


def atoms_of(n, found):
    if is_atom(n):
        if not any(n is other for other in found):
            found.append(n)
    elif n.dtype in (BOOL, "i32") and n.op != "const":
        if n.op == "static":
            raise Unrecordable("a status that differs between flag values in more than its tests")
        for arg in n.args:
            atoms_of(arg, found)
    return found


def evaluate(n, truth):
    if n in truth:
        return truth[n]
    if n.op == "const":
        return n.value
    values = [evaluate(arg, truth) for arg in n.args]
    if n.op == "select":
        return values[1] if values[0] else values[2]
    if n.op in ("and", "or"):
        return (values[0] and values[1]) if n.op == "and" else (values[0] or values[1])
    if n.op in ("eq", "ne"):
        return (values[0] == values[1]) == (n.op == "eq")
    raise Unrecordable(f"{n.op} in a status or a condition")


def decide(values, order):
    """Decision tree over the atoms ``order``, ``(atom, its bit)`` each: a value, or (atom, if
    true, if false). ``values`` holds ``{outcome of the atoms as bits: value}``."""
    if len(set(values.values())) == 1:
        return next(iter(values.values()))
    (atom, bit), rest = order[0], order[1:]
    high = decide({bits: value for bits, value in values.items() if bits >> bit & 1}, rest)
    low = decide({bits: value for bits, value in values.items() if not bits >> bit & 1}, rest)
    return high if same_tree(high, low) else (atom, high, low)


def same_tree(a, b):
    if isinstance(a, tuple) and isinstance(b, tuple):
        return a[0] is b[0] and same_tree(a[1], b[1]) and same_tree(a[2], b[2])
    return not isinstance(a, tuple) and not isinstance(b, tuple) and a is b or (
        type(a) is type(b) is int and a == b
    )


def join(tree, clear=()):
    """Non-finite tests along a path become tests of all the values tested so far, so that two
    in a row with one outcome are a single test and every test reads one combined word."""
    if not isinstance(tree, tuple):
        return tree
    atom, high, low = tree
    if atom.op != "nonfinite":
        return (atom, join(high, clear), join(low, clear))
    atom = nonfinite_set(tuple(clear) + atom.args)
    high, low = join(high, clear), join(low, atom.args)
    if isinstance(low, tuple) and low[0].op == "nonfinite" and same_tree(low[1], high):
        return low
    return (atom, high, low)


def size(tree):
    return 1 + size(tree[1]) + size(tree[2]) if isinstance(tree, tuple) else 0


# Above this number of independent tests the search for the smallest tree, which goes through
# every order of the tests, takes too long; the status or condition is written as in the formula.
SEARCHED_TESTS = 6


def searched(n):
    return len(atoms_of(n, [])) <= SEARCHED_TESTS


def best_tree(n):
    """The smallest decision tree of ``n``, searched for once."""
    if n.tree is None:
        atoms = [(atom, bit) for bit, atom in enumerate(atoms_of(n, []))]
        values = {
            bits: evaluate(n, {atom: bool(bits >> bit & 1) for atom, bit in atoms}) for bits in range(1 << len(atoms))
        }
        n.tree = (min((join(decide(values, order)) for order in itertools.permutations(atoms)), key=size),)
    return n.tree[0]


# ---- places and order ----

# An ``if`` of the formula is written as a branch when one of its sides holds at least this
# much work that only it needs. Below it both sides are computed and a selection chooses.
BRANCH_WORK = 12
# The work of an operation where it is not one.
WORK = {"div": 8, "sqrt": 8, "log": 16, "exp": 16, "sin": 16, "cos": 16, "acos": 16, "pow": 32,
        "load": 0, "const": 0, "quiet_nan": 0}


def is_number(n):
    """Whether ``n`` is a value of the element type or a bit pattern: what occupies registers."""
    return n.dtype in FLOATS or is_bits(n)


def is_derived(n):
    """Whether ``n`` is a status or a condition made of tests. It is written from its tests
    wherever it is needed."""
    if n.dtype == "i32" and not is_bits(n):
        return n.op not in ("load", "const")
    return n.dtype == BOOL and not is_atom(n)


def tests_of(n):
    """The tests a derived value is written from."""
    found, seen, stack = [], set(), [n]
    while stack:
        m = stack.pop()
        if m not in seen:
            seen.add(m)
            if is_derived(m):
                stack.extend(reversed(m.args))
            elif m.dtype == BOOL:
                found.append(m)
    return found


def shared(a, b):
    """The innermost place that holds two places."""
    length = 0
    while length < min(len(a), len(b)) and a[length] == b[length]:
        length += 1
    return a[:length]


class Branch:
    """One ``if`` of the formula: its test, the selections it left, the place it is written at,
    and the tests inside a side that a status outside reads."""

    def __init__(self, test):
        self.test, self.chosen, self.place, self.exports = test, [], None, {}


class Plan:
    """Where and in which order the values of ``results`` are computed.

    A place is the path of sides ``(branch, 0 or 1)`` from the top of the body. A value belongs
    to the innermost place that holds all its uses, so a side holds the work that nothing else
    needs. A status is written after the branches and may read a comparison made inside a
    side: that is false where the other side runs, and the status does not depend on it there."""

    def __init__(self, results):
        self.results = list(dict.fromkeys(results))
        self.refused = set()
        while not self.arranged():
            pass
        self.graph = self.waiting()

    def below(self, item):
        """What ``item``, a value or a branch, is computed from."""
        if isinstance(item, Branch):
            return [item.test] + [arg for n in item.chosen for arg in n.args[1:]]
        return [self.branch_of[item]] if item in self.branch_of else list(item.args)

    def walked(self, roots):
        """Every value and branch behind what it is computed from, or None after refusing the
        branches of a cycle: selections of one ``if`` that depend on each other."""
        done, state, path = [], {}, []
        for root in roots:
            stack = [(root, False)]
            while stack:
                item, leaving = stack.pop()
                if leaving:
                    state[item] = "done"
                    done.append(path.pop())
                elif item not in state:
                    state[item] = "open"
                    path.append(item)
                    stack.append((item, True))
                    for below in reversed(self.below(item)):
                        if state.get(below) == "open":
                            start = next(k for k, held in enumerate(path) if held is below)
                            cycle = {id(held) for held in path[start:]}
                            self.refused |= {key for key, branch in self.branches.items() if id(branch) in cycle}
                            return None
                        if below not in state:
                            stack.append((below, False))
        return done

    def use(self, n, place):
        """``n`` is needed at ``place``."""
        self.place[n] = shared(self.place[n], place) if n in self.place else place
        if is_derived(n):
            # Its tests for non-finite values are joined with each other, so the values they
            # read are needed where it is written.
            for test in tests_of(n):
                if test.op == "nonfinite":
                    self.place[test] = shared(self.place.get(test, place), place)

    def arranged(self):
        """Place every value. False if an ``if`` was refused, to be written as selections."""
        self.branches, self.branch_of = {}, {}
        everything = self.walked(self.results)
        for n in sorted(everything, key=lambda n: n.order):
            key = (n.branch, n.args[0]) if n.op == "select" and n.branch is not None else None
            if key is not None and key not in self.refused:
                self.branch_of[n] = self.branches.setdefault(key, Branch(n.args[0]))
                self.branch_of[n].chosen.append(n)
        everything = self.walked(self.results)
        if everything is None:
            return False
        self.place = {}
        for n in self.results:
            self.use(n, ())
        for item in reversed(everything):
            if isinstance(item, Branch):
                self.use(item.test, item.place)
                for n in item.chosen:
                    for side in (0, 1):
                        self.use(n.args[1 + side], item.place + ((item, side),))
            elif item in self.branch_of:
                branch = self.branch_of[item]
                branch.place = self.place[item] if branch.place is None else shared(branch.place, self.place[item])
            else:
                for arg in item.args:
                    self.use(arg, self.place[item])
        work = {}
        for n, place in self.place.items():
            for side in place if is_number(n) else ():
                work[side] = work.get(side, 0) + WORK.get(n.op, 1)
        small = {key for key, branch in self.branches.items()
                 if max(work.get((branch, side), 0) for side in (0, 1)) < BRANCH_WORK}
        self.refused |= small
        if small:
            return False
        for n in filter(is_derived, list(self.place)):
            for test in tests_of(n):
                for branch, _ in self.place[test][len(self.place[n]):]:
                    branch.exports[test] = True
        return True

    def written_at(self, n):
        """Whether ``n`` has a statement of its own in the order; the others are written where
        they are first needed."""
        if n.dtype == BOOL:
            return n.op in COMPARISON and is_atom(n)
        return is_number(n) and n.op not in ("load", "const", "quiet_nan")

    def needs(self, item, memo):
        """The values with a statement of their own that ``item`` reads, through the others."""
        found = []
        for arg in item.args:
            if self.written_at(arg):
                found.append(arg)
            elif arg.args:
                if arg not in memo:
                    memo[arg] = self.needs(arg, memo)
                found.extend(memo[arg])
        return found

    def waiting(self):
        """``(levels, waits, readers, kept)``: the values and branches of every place, what each
        waits for and is read by within its place, and those held to the end of their place."""
        items = [n for n in self.place if self.written_at(n) and n not in self.branch_of] + list(self.branches.values())
        levels, waits, readers, memo = {}, {item: set() for item in items}, {item: set() for item in items}, {}
        kept = {self.branch_of.get(n, n) for n in self.results}
        for item in items:
            here = item.place if isinstance(item, Branch) else self.place[item]
            levels.setdefault(here, []).append(item)
            if isinstance(item, Branch):
                reads = [(item.test, here)]
                reads += [(n.args[1 + side], here + ((item, side),)) for n in item.chosen for side in (0, 1)]
                needed = [
                    (m, place) for n, place in reads for m in ([n] if self.written_at(n) else self.needs(n, memo))
                ]
            else:
                needed = [(n, here) for n in self.needs(item, memo)]
            for n, place in needed:
                source = self.branch_of.get(n, n)
                where = source.place if isinstance(source, Branch) else self.place[n]
                level = len(shared(where, place))
                before = where[level][0] if len(where) > level else source
                after = place[level][0] if len(place) > level else item
                if isinstance(item, Branch) and level > len(here):
                    # What a side chooses is read at its end, after everything computed in it.
                    kept.add(before)
                elif before is not after:
                    waits[after].add(before)
                    readers[before].add(after)
        return levels, waits, readers, kept

    def ordered(self, rank, freeing):
        """``{place: values and branches in order}``: each time one whose operands are computed,
        the one of least ``rank``; with ``freeing`` the one that leaves the fewest values held,
        and among those the one of least ``rank``."""
        levels, waits, readers, kept = self.graph
        rank = dict(rank)
        for branch in self.branches.values():
            rank[branch] = min(rank[n] for n in branch.chosen)

        def held(item):
            """How many registers ``item`` takes when it is computed, or gives when it is read last."""
            return sum(map(is_number, item.chosen)) if isinstance(item, Branch) else is_number(item)

        out = {}
        for place, members in levels.items():
            missing = {item: len(waits[item]) for item in members}
            unread = {item: len(readers[item]) for item in members}
            number = {item: k for k, item in enumerate(members)}
            change = {item: held(item) if freeing else 0 for item in members}
            if freeing:
                for item in members:
                    if unread[item] == 1 and item not in kept:
                        change[next(iter(readers[item]))] -= held(item)
            ready = [(change[item], rank[item], number[item], item) for item in members if not missing[item]]
            heapq.heapify(ready)
            out[place], done = [], set()
            while ready:
                entry = heapq.heappop(ready)
                item = entry[3]
                if item in done or entry[0] != change[item]:
                    continue
                done.add(item)
                out[place].append(item)
                for reader in readers[item]:
                    missing[reader] -= 1
                    if not missing[reader]:
                        heapq.heappush(ready, (change[reader], rank[reader], number[reader], reader))
                for source in waits[item] if freeing else ():
                    unread[source] -= 1
                    if unread[source] == 1 and source not in kept:
                        last = next(reader for reader in readers[source] if reader not in done)
                        change[last] -= held(source)
                        if not missing[last]:
                            heapq.heappush(ready, (change[last], rank[last], number[last], last))
            if len(out[place]) != len(members):
                raise Unrecordable("a branch that waits for itself")
        return out


# ---- writing ----


def literal(value):
    """Hexadecimal literal of a finite constant: exact in f64, and rounded once to f32."""
    sign, _, text = value.hex().rpartition("0x")
    mantissa, _, exponent = text.partition("p")
    return f"{sign}0x{mantissa.rstrip('0').rstrip('.')}p{exponent}"


# In place of the value of a line: it opens the first or the second side of a branch, or ends it.
IF, ELSE, END = object(), object(), object()


class Body:
    def __init__(self, row):
        self.row, self.lines, self.names, self.words, self.uses, self.depth = row, [], {}, {}, [], 1
        self.pointers = [name for name, _, _ in row["inputs"]]
        for name in self.pointers + [name for name, _ in row["outputs"]]:
            if re.fullmatch(r"[vwbs]\d+|T|flags", name):
                raise ValueError(f"{row['name']}: the name {name} is taken by the generated code")

    def define(self, n, ctype, prefix, text, operands=()):
        self.names[n] = f"{prefix}{len(self.lines)}"
        self.line(f"const {ctype} {self.names[n]} = {text};", n, operands)
        return self.names[n]

    def line(self, text, n=None, operands=()):
        """One line, the value it computes and the values it reads."""
        self.lines.append("  " * self.depth + text)
        self.uses.append((n, tuple(operands)))

    def compute(self, n):
        """The statement of one value or test."""
        if n.dtype == BOOL:
            self.atom(n)
        elif n.dtype in FLOATS:
            self.value(n)
        else:
            self.integer(n)

    def statements(self, plan, order, place=()):
        """The values and branches of ``place`` in their order."""
        for item in order.get(place, ()):
            if isinstance(item, Branch):
                self.branch(plan, order, item)
            else:
                self.compute(item)

    def branch(self, plan, order, branch):
        """``if (test) {...} else {...}``: each side computes what only it needs and assigns
        the values the ``if`` chooses."""
        test = self.condition(branch.test)
        chosen = [n for n in branch.chosen if is_number(n)]
        results = {}
        for n in [*chosen, *branch.exports]:
            bits = ("decltype(nw_bits(T(0)))", "w")
            ctype, prefix = ("T", "v") if n.dtype in FLOATS else ("bool", "b") if n.dtype == BOOL else bits
            results[n] = f"{prefix}{len(self.lines)}"
            self.line(f"{ctype} {results[n]};")
        for side, opening in enumerate((f"if ({test}) {{", "} else {")):
            self.line(opening, ELSE if side else IF)
            names, words = dict(self.names), dict(self.words)
            self.depth += 1
            inside = branch.place + ((branch, side),)
            self.statements(plan, order, inside)
            for n in chosen:
                value = n.args[1 + side]
                self.line(f"{results[n]} = {self.value(value) if n.dtype in FLOATS else self.integer(value)};", n, (value,))
            for n in branch.exports:
                here = plan.place[n][: len(inside)] == inside
                self.line(f"{results[n]} = {self.atom(n) if here else 'false'};")
            self.depth -= 1
            self.names, self.words = names, words
        self.line("}", END)
        self.names.update(results)

    def value(self, n):
        """Name or literal of a value of the element type."""
        if n in self.names:
            return self.names[n]
        if n.op == "const":
            return f"T({literal(n.value)})"
        if n.op == "quiet_nan":
            return "nw_quiet_nan(T(0))"
        if n.op == "load":
            return self.define(n, "T", "v", f"{self.pointers[n.value[0]]}[{n.value[1]}]")
        if n.op == "bit_cast":
            return self.define(n, "T", "v", f"nw_from_bits({self.integer(n.args[0])})", n.args)
        if n.op in ARITHMETIC:
            a, b = (self.value(arg) for arg in n.args)
            return self.define(n, "T", "v", f"{a} {ARITHMETIC[n.op]} {b}", n.args)
        if n.op == "neg":
            return self.define(n, "T", "v", f"-{self.value(n.args[0])}", n.args)
        if n.op in FUNCTIONS:
            arguments = ", ".join([self.value(arg) for arg in n.args])
            return self.define(n, "T", "v", f"{FUNCTIONS[n.op]}({arguments})", n.args)
        if n.op == "select":
            a, b = self.value(n.args[1]), self.value(n.args[2])
            return self.define(n, "T", "v", f"{self.condition(n.args[0])} ? {a} : {b}", n.args[1:])
        if n.op == "static":
            a, b = self.value(n.args[0]), self.value(n.args[1])
            return self.define(n, "T", "v", f"(flags & {1 << n.value}) ? {b} : {a}", n.args)
        raise Unrecordable(f"{self.row['name']}: no C++ for {n.op} of {n.dtype}")

    def integer(self, n):
        """Name or literal of an integer: a status operand, a bit pattern or a constant. The
        literal is marked, because one of a bit pattern may differ between the types."""
        if n in self.names:
            return self.names[n]
        if n.op == "const":
            return f"INT({n.value})"
        if n.op == "bit_cast":
            return self.define(n, "auto", "w", f"nw_bits({self.value(n.args[0])})", n.args)
        if is_bits(n):
            a, b = (self.integer(arg) for arg in n.args)
            text = f"{a} {BITS[n.op]} {b}" if n.op in BITS else f"{a} {'>' if n.op == 'max' else '<'} {b} ? {a} : {b}"
            return self.define(n, "auto", "w", text, n.args)
        if n.op == "load":
            return self.define(n, "i32", "s", f"{self.pointers[n.value[0]]}[{n.value[1]}]")
        raise Unrecordable(f"{self.row['name']}: no C++ for {n.op} of {n.dtype} in a comparison")

    def word(self, values):
        """Name of the OR of the exponent-carry words of ``values``, built on the largest one there is."""
        key = frozenset(values)
        if key not in self.words:
            base = max((k for k in self.words if k < key), key=len, default=frozenset())
            name = self.words.get(base)
            for n in sorted(key - base, key=lambda n: n.order):
                carry = f"nw_exponent_carry({self.value(n)})"
                name, before = f"w{len(self.lines)}", name
                self.line(f"const auto {name} = {before + ' | ' if before else ''}{carry};", None, (n,))
            self.words[key] = name
        return self.words[key]

    def atom(self, n):
        if n not in self.names:
            if n.op == "nonfinite":
                text = f"nw_carry_set({self.word(n.args)})"
            elif n.op == "static":
                a, b = self.condition(n.args[0]), self.condition(n.args[1])
                text = f"(flags & {1 << n.value}) ? {b} : {a}"
            else:
                a, b = (self.integer(arg) if arg.dtype in INTS else self.value(arg) for arg in n.args)
                text = f"{a} {COMPARISON[n.op]} {b}"
            self.define(n, "bool", "b", text, n.args if n.op != "nonfinite" else ())
        return self.names[n]

    def tree(self, tree, ctype):
        """The text of a decision tree. Every choice below the top one is a statement of its own
        between names and constants: a nested choice would be control flow until the compiler
        folds it, and before that the compiler moves values computed earlier behind it, which
        then all are held at once."""
        if not isinstance(tree, tuple):
            return str(tree).lower() if ctype == "bool" else str(tree)
        test, sides = self.atom(tree[0]), []
        for side in tree[1:]:
            text = self.tree(side, ctype)
            if isinstance(side, tuple):
                name = f"{ctype[0].replace('i', 's')}{len(self.lines)}"
                self.line(f"const {ctype} {name} = {text};")
                text = name
            sides.append(text)
        return f"{test} ? {sides[0]} : {sides[1]}"

    def condition(self, n):
        """Name of a bool: an atom, the negation of an OR of atoms, or a tree of choices."""
        if n in self.names:
            return self.names[n]
        if is_atom(n):
            return self.atom(n)
        if not searched(n):
            return self.define(n, "bool", "b", self.as_written(n))
        tree, chain = best_tree(n), []
        walk = tree
        while isinstance(walk, tuple) and walk[1] is False:
            chain.append(walk[0])
            walk = walk[2]
        if walk is True and chain:
            text = f"!({' | '.join(self.atom(a) for a in chain)})"
        else:
            text = self.tree(tree, "bool")
        return self.define(n, "bool", "b", text)

    def status(self, n):
        if n not in self.names:
            if n.op == "static":
                a, b = self.status(n.args[0]), self.status(n.args[1])
                self.define(n, "i32", "s", f"(flags & {1 << n.value}) ? {b} : {a}")
            elif not searched(n):
                self.define(n, "i32", "s", self.as_written(n))
            else:
                self.define(n, "i32", "s", self.tree(best_tree(n), "i32"))
        return self.names[n]

    def as_written(self, n):
        """One operation of a status or a condition on the names of its operands."""
        if n.op in ("and", "or"):
            a, b = (self.condition(arg) for arg in n.args)
            return f"{a} {'&' if n.op == 'and' else '|'} {b}"
        if n.op == "select" or (n.op in ("eq", "ne") and n.args[0].dtype == "i32"):
            a, b = (str(arg.value) if arg.op == "const" else self.status(arg) for arg in n.args[-2:])
            return f"{self.condition(n.args[0])} ? {a} : {b}" if n.op == "select" else f"{a} {COMPARISON[n.op]} {b}"
        raise Unrecordable(f"{self.row['name']}: {n.op} in a status or a condition")

    def store(self, target, n, text):
        self.line(f"{target} = {text};", None, (n,))

    def live(self, loaded_first=False):
        """Largest number of element-type values held at once in the order written: an operand
        from its first use and every value until its last use, a store included.

        With ``loaded_first`` every operand entry the body reads is held from the start, as in
        a caller that loads its operands before the operation and whose compiler does not move
        the loads. A compiler can reach any number between the two, or below by reordering."""
        uses = self.uses
        if loaded_first:
            loads = [(n, ()) for n in dict.fromkeys(n for n, _ in uses if isinstance(n, Node) and n.op == "load")]
            uses = loads + [use for use in uses if not isinstance(use[0], Node) or use[0].op != "load"]
        return self.held(uses)

    def needed(self):
        """What orders are compared by. The device compiler moves some loads of operands to
        their uses and not others, so the count without the operands and the count with all of
        them loaded first are added; then the count with each loaded at its first use."""
        loads = {n for n, _ in self.uses if isinstance(n, Node) and n.op == "load"}
        return self.held(self.uses, loads) + self.live(loaded_first=True), self.live()

    @staticmethod
    def held(uses, free=()):
        """Largest number of values held at once over the statements ``uses``, those of ``free``
        not counted. Read from the end: what is held before a branch is what either side needs."""
        after, peak, outside = set(), 0, []
        for n, operands in reversed(uses):
            if n is END:
                outside.append(after)
                after = set(after)
            elif n is ELSE:
                outside.append(after)
                after = set(outside[-2])
            elif n is IF:
                after = after | outside.pop()
                outside.pop()
            else:
                read = {m for m in operands if is_number(m) and m.op not in ("const", "quiet_nan") and m not in free}
                made = {n} if isinstance(n, Node) and is_number(n) and n not in free else set()
                peak = max(peak, len(after | made | read))
                after = after - made | read
        return peak


# The results are computed one after the other, each completely, unless another order holds at
# most this part of the values: for less, an order that mixes the results can cost a CPU more
# than it saves.
WORTHWHILE = 0.92


def demanded(plan, roots):
    """The rank of every value when each of ``roots`` in turn is computed completely, an operand
    before the operation and the first operand first."""
    return {n: k for k, n in enumerate(plan.walked(roots)) if isinstance(n, Node)}


def closure(n, seen):
    if id(n) not in seen:
        seen.add(id(n))
        for arg in n.args:
            closure(arg, seen)
    return seen


def by_need(results):
    """``results``, each time the one that needs the fewest values not yet computed."""
    needs = [closure(n, set()) for n in results]
    left, done, out = list(range(len(results))), set(), []
    while left:
        pick = min(left, key=lambda k: (len(needs[k] - done), k))
        left.remove(pick)
        done |= needs[pick]
        out.append(results[pick])
    return out


def write(table, row, dtype):
    """``(lines of the body, values held at once)`` for one element type."""
    out = written(table, row, dtype)
    return out.lines, out.live()


def written(table, row, dtype):
    """The ``Body`` of one element type, all its lines written."""
    Node.table.clear()
    outputs = record(table, row, dtype)
    results = []
    for (name, signature), entries in zip(row["outputs"], outputs):
        for k, entry in enumerate(entries):
            results.append((f"{name}[{k}]" if table.shape(signature) else f"*{name}", entry, signature))
    plan = Plan([entry for _, entry, _ in results])
    ranks = [demanded(plan, plan.results), {n: n.rank for n in plan.place}, demanded(plan, by_need(plan.results))]
    orders = [plan.ordered(rank, freeing) for rank in ranks for freeing in (False, True)]
    # Without a branch the first order needs no plan: each result asks for what it needs.
    plain = arranged_body(row, results, plan, orders[0] if plan.branches else {})
    others = [arranged_body(row, results, plan, order) for order in orders[1:]]
    best = min(others, key=lambda out: out.needed())
    if plan.branches:
        return min(best, plain, key=lambda out: out.needed())
    return best if best.needed()[0] <= WORTHWHILE * plain.needed()[0] else plain


def arranged_body(row, results, plan, order):
    out = Body(row)
    out.statements(plan, order)
    texts = [out.status(entry) if signature == "i" else out.value(entry) for _, entry, signature in results]
    for (target, entry, _), text in zip(results, texts):
        out.store(target, entry, text)
    return out


def one_text(row, single, double):
    """The lines of both types as one template. They must be equal, except that a constant may
    have a value per type (a tolerance in units of the rounding of the type): it is written as
    ``nw_by_type(T(0), f32 value, f64 value)``, and an integer constant of a bit pattern (an
    exponent mask) as ``nw_int_by_type(T(0), i32 value, i64 value)``."""
    different = Unrecordable(f"{row['name']}: the f32 and f64 formulas differ in more than their type and constants")
    if len(single[0]) != len(double[0]) or single[1] != double[1]:
        raise different
    constant = re.compile(r"(?:T|INT)\((-?(?:0x[0-9a-f.]+p[-+])?\d+)\)")
    lines = []
    for a, b in zip(single[0], double[0]):
        if a != b:
            if constant.sub("T()", a) != constant.sub("T()", b):
                raise different
            values = iter(zip(constant.findall(a), constant.findall(b)))

            def typed(match):
                x, y = next(values)
                if x == y:
                    return match.group(0)
                if match.group(0).startswith("INT"):
                    return f"nw_int_by_type(T(0), {int(x):#x}, {int(y):#x})"
                return f"nw_by_type(T(0), {x}, {y})"

            a = constant.sub(typed, a)
        lines.append(re.sub(r"\bINT\((-?\d+)\)", integer_literal, a))
    return lines, single[1]


def integer_literal(match):
    """An integer constant with one value for both types. The decimal -2147483648 is a long in
    C++, so it would widen the expression of an f32 body; every other i32 literal is an int."""
    value = int(match.group(1))
    return f"nw_int_by_type(T(0), {value:#x}, {value:#x})" if value == RANGE["i32"][0] else str(value)


def body(table, row):
    """``(text of the file of one operation, values held at once, arithmetic operations,
    function calls and integer operations on bit patterns)``."""
    Node.table.clear()
    lines, peak = one_text(row, *[write(table, row, dtype) for dtype in FLOATS])
    name = row["name"]
    results = [f"{'i32' if signature == 'i' else 'T'} *{output}" for output, signature in row["outputs"]]
    operands = [f"const {'i32' if signature == 'i' else 'T'} *{operand}" for operand, signature, _ in row["inputs"]]
    flags = ["i32 flags"] if row["static"] else []
    module, _, function = row["function"].partition(":")
    arithmetic = [line for line in lines if "const T" in line]
    counts = [sum(1 for line in arithmetic if f" {symbol} " in line) for symbol in "+-*/"]
    calls = [sum(1 for line in arithmetic if f" = {helper}(" in line) for helper in FUNCTIONS.values()]
    # The words of the non-finite tests are not counted.
    bits = sum(1 for line in lines if "const auto" in line and "nw_exponent_carry(" not in line)
    called = ", ".join(f"{count} {op}" for op, count in zip(FUNCTIONS, calls) if count)
    text = [
        "// Generated by misc/nw_tools/native-gen/nwgen.py; do not edit. Change the Python",
        "// formula or the generator and run nwgen.py --write.",
        "//",
        f"// {name}: the inline form of {module}.{function}, recorded.",
        f"// {sum(counts[:2])} additions and subtractions, {counts[2]} multiplications, {counts[3]} divisions;",
        *([f"// functions: {called};"] if called else []),
        *([f"// {bits} integer operations on bit patterns;"] if bits else []),
        f"// at most {peak} values of the element type held at once in this order.",
        "// Operands and results never overlap: the caller gives each its own storage.",
        "// clang-format off",
        'extern "C++" {',
        "namespace nw_native {",
        "template <typename T>",
        f"inline void generated_{name}({', '.join(results + operands + flags)}) {{",
        *lines,
        "}",
        "}  // namespace nw_native",
        '}  // extern "C++"',
    ]
    arguments = [output for output, _ in row["outputs"]] + [operand for operand, _, _ in row["inputs"]]
    for dtype in FLOATS:
        pointers = [f"{'i32' if signature == 'i' else dtype} *{output}" for output, signature in row["outputs"]]
        pointers += [f"{'i32' if signature == 'i' else dtype} *{operand}" for operand, signature, _ in row["inputs"]]
        pointers += ["i32 *flags"] * bool(flags)
        text += [
            "",
            f"void nw_{name}_{dtype}({', '.join(pointers)}) {{",
            f"  nw_native::generated_{name}<{dtype}>({', '.join(arguments + ['*flags'] * bool(flags))});",
            "}",
        ]
    return "\n".join(text + ["// clang-format on", ""]), peak, sum(counts) + sum(calls) + bits


def generate(table):
    """``{path: text}`` of every output: one file per operation and the two lists."""
    files, includes, rows = {}, [], []
    for row in table.GENERATED:
        text, _, operations = body(table, row)
        check_native_form(table, row)
        files[BODIES / f"{row['name']}.h"] = text
        includes.append(f'#include "{row["name"]}.h"')
        inputs = " ".join([signature for _, signature, _ in row["inputs"]] + ["i"] * bool(row["static"]))
        outputs = " ".join(signature for _, signature in row["outputs"])
        cpu = row.get("cpu") or ("inline" if operations <= table.CPU_INLINE_OPERATIONS else "call")
        called = "true" if cpu == "call" else "false"
        rows.append(f'PER_NW_GENERATED_OP({row["name"]}, "{inputs}", "{outputs}", {called})')
    notice = (
        "// Generated by misc/nw_tools/native-gen/nwgen.py from python/taichi/nw/_native_table.py;\n"
        "// do not edit. One line per generated operation, in the order of the operation ids.\n"
    )
    columns = (
        "// Name, operand signatures, result signatures (f: the element type, with a shape;\n"
        "// i: an i32 scalar, as an operand the flags of the compile-time keywords), and\n"
        "// whether the body is a call on the CPU backends by default.\n"
    )
    files[BODIES / "list.h"] = notice + "\n".join(includes) + "\n"
    files[ROWS] = notice + columns + "\n".join(rows) + "\n"
    return files


def folded(n, memo):
    """The value ``n`` as Taichi simplifies the inline form with fast math: ``x - x`` and a
    product with zero are zero, and a sum with zero is its other term. A non-finite operand
    or product that the formula reads only through such a term does not reach the inline form
    then."""
    if n not in memo:
        args = [folded(arg, memo) for arg in n.args]
        zero = [arg.op == "const" and arg.dtype in FLOATS and arg.value == 0 for arg in args]
        if n.op == "sub" and args[0] is args[1] or n.op == "mul" and any(zero):
            memo[n] = node("const", n.dtype, value=0.0)
        elif n.op == "add" and any(zero):
            memo[n] = args[1] if zero[0] else args[0]
        elif n.op == "sub" and zero[1]:
            memo[n] = args[0]
        elif n.op == "nonfinite":
            memo[n] = nonfinite_set(args)
        else:
            memo[n] = node(n.op, n.dtype, *args, value=n.value) if args else n
    return memo[n]


def evaluate_arrays(table, row, source, target, rewrite=None):
    """Evaluate the recorded formula on the operands of the file ``source`` with NumPy.

    Written to ``target`` for every combination ``v`` of the compile-time
    keywords and every result: ``v/result/value``, computed in the type of the
    operands in the order of the formula, and for a result of the element type
    ``v/result/magnitude`` in f64, the sum of the magnitudes of the terms of
    each entry (|a| + |b| for a sum, the product of the magnitudes for a
    product, |a| |b| / b^2 with the magnitudes for a quotient). A rounding or a
    reordering of the terms changes an entry by a few units of rounding of it.
    For a status ``v/result/folded`` is its value after the simplifications of
    ``folded``: with fast math the inline form reports it, a body the first.

    ``rewrite`` takes the recorded results, a list of nodes for each, and returns those to
    evaluate instead: a formula changed on purpose, for a test of the comparison. It may use
    the f32 operation ``fma`` (a b + c, rounded once), which no recording contains.
    """
    import numpy as np  # pylint: disable=import-outside-toplevel

    data = np.load(source)
    fp = data[row["inputs"][0][0]].dtype  # the first operand is of the element type
    count = len(data[row["inputs"][0][0]])
    operands = [data[name].reshape(count, -1) for name, _, _ in row["inputs"]]
    Node.table.clear()
    outputs = record(table, row, str(np.dtype(fp)).replace("float", "f"))
    if rewrite is not None:
        outputs = rewrite(outputs)
    out = {}
    with np.errstate(all="ignore"):
        for v in range(1 << len(row["static"])):
            values, sizes, simple = {}, {}, {}

            def value(n):
                if n not in values:
                    a = [value(arg) for arg in n.args]
                    if n.op == "load":
                        r = operands[n.value[0]][:, n.value[1]]
                    elif n.op == "const":
                        r = {"i32": np.int32, "i64": np.int64}.get(n.dtype, fp.type)(n.value)
                    elif n.op == "quiet_nan":
                        r = fp.type("nan")
                    elif n.op in ARITHMETIC:
                        r = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}[n.op](*a)
                    elif n.op == "neg":
                        r = -a[0]
                    elif n.op == "fma" and n.dtype == "f32":
                        # The product of two f32 values is exact in f64.
                        a, b, c = (np.float64(x) for x in a)
                        r = np.float32(a * b + c)
                    elif n.op == "bit_cast":
                        r = np.asarray(a[0]).view(getattr(np, n.dtype.replace("i", "int").replace("f", "float")))
                    elif n.op in ("bit_and", "shr"):
                        r = (np.bitwise_and if n.op == "bit_and" else np.right_shift)(*a)
                    elif n.op in FUNCTIONS:
                        # fmax and fmin return the other operand for a NaN, as llvm.maxnum does.
                        r = {"sqrt": np.sqrt, "abs": np.abs, "log": np.log, "max": np.fmax, "min": np.fmin,
                             "exp": np.exp, "sin": np.sin, "cos": np.cos, "acos": np.arccos,
                             "pow": np.power}[n.op](*a)
                    elif n.op == "select":
                        r = np.where(a[0], a[1], a[2])
                    elif n.op == "static":
                        r = a[v >> n.value & 1]
                    elif n.op == "nonfinite":
                        r = np.logical_or.reduce([~np.isfinite(x) for x in a])
                    elif n.op in COMPARISON:
                        r = getattr(np, {"lt": "less", "le": "less_equal", "gt": "greater", "ge": "greater_equal",
                                         "eq": "equal", "ne": "not_equal"}[n.op])(*a)
                    elif n.op in ("and", "or"):
                        r = (np.logical_and if n.op == "and" else np.logical_or)(*a)
                    else:
                        raise Unrecordable(f"{row['name']}: no evaluation of {n.op}")
                    values[n] = r
                return values[n]

            def size(n):
                if n not in sizes:
                    a = [size(arg) for arg in n.args if arg.dtype in FLOATS]
                    if n.op in ("load", "const", "bit_cast"):
                        r = np.abs(np.float64(value(n)))
                    elif n.op == "quiet_nan":
                        r = np.float64("nan")
                    elif n.op in ("add", "sub"):
                        r = a[0] + a[1]
                    elif n.op == "mul":
                        r = a[0] * a[1]
                    elif n.op == "fma":
                        r = a[0] * a[1] + a[2]
                    elif n.op == "div":
                        r = a[0] * a[1] / np.square(np.float64(value(n.args[1])))
                    elif n.op in ("neg", "abs"):
                        r = a[0]
                    elif n.op in ("max", "min"):
                        # Either operand may be the result once the operands are perturbed.
                        r = np.maximum(a[0], a[1])
                    elif n.op in ("sqrt", "log"):
                        # The result, and the terms of the argument divided by sqrt(x) (twice
                        # the derivative) and by x (the derivative). With the second part a
                        # logarithm has a magnitude of at least 1, which also holds an
                        # approximate device logarithm with a bounded absolute error.
                        x = np.abs(np.float64(value(n.args[0])))
                        slope = np.sqrt(x) if n.op == "sqrt" else x
                        through = np.where(a[0] == 0, 0.0, a[0] / slope)
                        r = np.abs(np.float64(value(n))) + through
                    elif n.op == "exp":
                        # A change d of the argument changes the result by the factor exp(d).
                        r = np.abs(np.float64(value(n))) * (1.0 + a[0])
                    elif n.op in ("sin", "cos"):
                        # The slope is at most 1. An argument with terms has a magnitude of at
                        # least 1, which holds an approximate device function with a bounded
                        # absolute error; for a large argument the terms hold any result.
                        r = np.where(a[0] == 0, np.abs(np.float64(value(n))), 1.0 + a[0])
                    elif n.op == "pow":
                        # x**y changes by the factor 1 + y dx / x + log(x) dy.
                        x = np.abs(np.float64(value(n.args[0])))
                        y = np.abs(np.float64(value(n.args[1])))
                        change = np.where(a[0] == 0, 0.0, y * a[0] / x) + np.where(a[1] == 0, 0.0, np.abs(np.log(x)) * a[1])
                        r = np.abs(np.float64(value(n))) * (1.0 + change)
                    elif n.op == "acos":
                        # The slope is 1 / sqrt(1 - x x): no bound at -1 and 1.
                        x = np.float64(value(n.args[0]))
                        r = np.abs(np.float64(value(n))) + np.where(a[0] == 0, 0.0, a[0] / np.sqrt(1.0 - x * x))
                    elif n.op == "select":
                        r = np.where(value(n.args[0]), a[0], a[1])
                    else:
                        r = a[v >> n.value & 1]
                    sizes[n] = r
                return sizes[n]

            for (name, signature), entries in zip(row["outputs"], outputs):
                shape = (count,) + table.shape(signature)
                kind = np.int32 if signature == "i" else fp
                columns = [np.broadcast_to(np.asarray(value(entry), dtype=kind), (count,)) for entry in entries]
                out[f"{v}/{name}/value"] = np.stack(columns, axis=1).reshape(shape)
                if signature == "i":
                    simplified = np.asarray(value(folded(entries[0], simple)), dtype=kind)
                    out[f"{v}/{name}/folded"] = np.broadcast_to(simplified, shape)
                else:
                    columns = [np.broadcast_to(np.float64(size(entry)), (count,)) for entry in entries]
                    out[f"{v}/{name}/magnitude"] = np.stack(columns, axis=1).reshape(shape)
    np.savez(target, **out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="rewrite the outputs")
    parser.add_argument("--body", metavar="OP", help="print one body and its register estimate")
    parser.add_argument("--evaluate", nargs="+", metavar="OP IN OUT", help="values and term magnitudes")
    args = parser.parse_args()
    sys.setrecursionlimit(20000)
    if args.evaluate:
        # Before the recorders, which stand in for a NumPy that is not imported yet.
        import numpy  # pylint: disable=import-outside-toplevel,unused-import
    install()
    table = load_table()
    if args.evaluate:
        for name, source, target in zip(*[iter(args.evaluate)] * 3, strict=True):
            evaluate_arrays(table, table.row(name), source, target)
        return 0
    if args.body:
        text, peak, operations = body(table, table.row(args.body))
        print(text)
        Node.table.clear()
        loaded = written(table, table.row(args.body), "f64").live(loaded_first=True)
        print(f"// {operations} arithmetic operations; registers at the peak: {peak} in f32, {2 * peak} in f64")
        print(f"// with all operands loaded first: {loaded} values, {loaded} registers in f32, {2 * loaded} in f64")
        return 0
    files = generate(table)
    stale = [path for path, text in files.items() if not path.exists() or path.read_text() != text]
    # A file of an operation that has no row any more.
    extra = [path for path in sorted(BODIES.glob("*.h")) if path not in files] if BODIES.exists() else []
    if args.write:
        BODIES.mkdir(exist_ok=True)
        for path in stale:
            path.write_text(files[path])
    for path in stale:
        print(("wrote " if args.write else "differs: ") + str(path.relative_to(PUBLIC)))
    for path in extra:
        print("not generated by any row, remove it: " + str(path.relative_to(PUBLIC)))
    return 1 if extra or (stale and not args.write) else 0


if __name__ == "__main__":
    sys.exit(main())
