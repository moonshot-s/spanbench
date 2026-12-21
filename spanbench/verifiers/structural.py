"""Check that calls match the parameters of a function definition.

Parse the parameter and argument lists separately. Check the argument count
and keyword names before running the program tests. Syntax alone cannot
determine whether positional arguments are in the intended order.
"""

from __future__ import annotations

import ast

from spanbench.verifiers.result import VerifyResult

# Wrap the list in a function definition or call so Python can parse it.
_PROBE = "_spanbench_probe"

CONSTRAINT_TYPE = "structural_agreement"


def parse_params(fill: str) -> tuple[list[str] | None, str | None]:
    """Parse a parameter-list fill. Returns (names, error_message)."""
    try:
        tree = ast.parse(f"def {_PROBE}({fill}):\n    pass\n")
    except SyntaxError as e:
        return None, f"is not a valid parameter list ({e.msg})"
    fn = tree.body[0]
    if not isinstance(fn, ast.FunctionDef):
        return None, "is not a valid parameter list"
    a = fn.args
    if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults:
        return None, (
            "must be a plain positional parameter list: no *args, **kwargs, "
            "default values, or keyword-only or positional-only parameters"
        )
    if any(arg.annotation is not None for arg in a.args):
        return None, "must not carry type annotations"
    names = [arg.arg for arg in a.args]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        return None, f"declares the parameter(s) {dupes} more than once"
    return names, None


def parse_args(fill: str) -> tuple[tuple[int, list[str]] | None, str | None]:
    """Parse an argument-list fill.

    Returns ((n_positional, keyword_names), error_message).
    """
    try:
        tree = ast.parse(f"{_PROBE}({fill})\n")
    except SyntaxError as e:
        return None, f"is not a valid argument list ({e.msg})"
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr):
        return None, "is not a single argument list"
    call = tree.body[0].value
    if not isinstance(call, ast.Call):
        return None, "is not a valid argument list"
    if any(isinstance(a, ast.Starred) for a in call.args):
        return None, (
            "must not use *unpacking: the number of arguments has to be "
            "readable from the text for the arity check to mean anything"
        )
    if any(kw.arg is None for kw in call.keywords):
        return None, "must not use **unpacking"
    return (len(call.args), [kw.arg for kw in call.keywords]), None


def _spec(instance) -> dict | None:
    for c in instance.constraints:
        if c.get("type") == CONSTRAINT_TYPE:
            return c
    return None


def check_structural_agreement(instance, response: dict) -> VerifyResult:
    """Arity and keyword-name agreement between a signature and its calls."""
    spec = _spec(instance)
    if spec is None:
        return VerifyResult(
            False,
            [
                f"instance {instance.id} has no {CONSTRAINT_TYPE!r} constraint but "
                f"was routed to the structural verifier"
            ],
        )

    fills = {int(k): v for k, v in response.items()}
    def_hole = int(spec["def_hole"])
    call_holes = [int(h) for h in spec["call_holes"]]

    reasons: list[str] = []

    params, err = parse_params(fills[def_hole])
    if err:
        # A missing signature prevents checking the callers.
        return VerifyResult(
            False,
            [
                f"hole {def_hole} is the function's parameter list and {err}: "
                f"{fills[def_hole]!r}"
            ],
        )
    assert params is not None

    n_params = len(params)
    for h in call_holes:
        parsed, err = parse_args(fills[h])
        if err:
            reasons.append(f"hole {h} is a call's argument list and {err}: {fills[h]!r}")
            continue
        assert parsed is not None
        n_pos, kw_names = parsed
        n_args = n_pos + len(kw_names)
        if n_args != n_params:
            reasons.append(
                f"hole {h} passes {n_args} argument(s) but the signature in "
                f"hole {def_hole} declares {n_params} parameter(s) "
                f"({', '.join(params) or 'none'}); the counts must match"
            )
        unknown = [kw for kw in kw_names if kw not in params]
        if unknown:
            reasons.append(
                f"hole {h} passes keyword argument(s) {unknown} that the "
                f"signature in hole {def_hole} does not declare; declared "
                f"parameters are {params}"
            )
        dupes = sorted({kw for kw in kw_names if kw_names.count(kw) > 1})
        if dupes:
            reasons.append(f"hole {h} passes keyword argument(s) {dupes} twice")

    details = {"params": params, "n_params": n_params}
    return VerifyResult(not reasons, reasons, details)
