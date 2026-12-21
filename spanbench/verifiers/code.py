"""Fill a Python template and run its tests.

The subprocess can execute arbitrary model or corpus code with the caller's
permissions. A temporary directory and timeout do not isolate it. Run this
verifier in an isolated environment.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

from spanbench.generation.schema import substitute
from spanbench.verifiers.result import VerifyResult

# Keep the last 1,200 characters of each stream for diagnostics.
_MAX_STDERR = 1200


def fill_source(instance, fills: dict) -> str:
    return substitute(instance.template, {int(k): v for k, v in fills.items()})


def run_code_tests(instance, response: dict, *, timeout: float = 10.0) -> VerifyResult:
    fills = {int(k): v for k, v in response.items()}
    source = fill_source(instance, fills)

    if "<HOLE_" in source:
        return VerifyResult(
            False, ["some <HOLE_i> markers are still unfilled"], {"filled_source": source}
        )

    # Check syntax before starting a subprocess.
    try:
        # Ignore warnings about escape sequences in the source. Syntax errors still fail.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            compile(source, "<filled>", "exec")
    except SyntaxError as e:
        return VerifyResult(
            False,
            [f"the filled program does not parse: {e.msg} at line {e.lineno}"],
            {"filled_source": source},
        )

    program = source + "\n\n" + instance.verify["tests"] + "\n"
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "candidate.py"
        path.write_text(program, encoding="utf-8")
        try:
            proc = subprocess.run(
                # Keep source warnings out of the feedback sent to the model.
                [sys.executable, "-W", "ignore::SyntaxWarning", str(path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=td,
            )
        except subprocess.TimeoutExpired:
            return VerifyResult(
                False,
                [
                    f"the tests did not finish within {timeout:g}s (likely an "
                    f"infinite loop in the filled program)"
                ],
                {"filled_source": source, "timeout": True},
            )

    details = {
        "filled_source": source,
        "returncode": proc.returncode,
        "stdout": proc.stdout[-_MAX_STDERR:],
        "stderr": proc.stderr[-_MAX_STDERR:],
    }
    if proc.returncode == 0:
        return VerifyResult(True, [], details)
    return VerifyResult(
        False,
        [
            f"the tests failed (exit {proc.returncode}). stderr:\n{proc.stderr[-_MAX_STDERR:].strip()}"
        ],
        details,
    )
