"""Regression guard for the uvicorn 0.55.0 upgrade.

uvicorn 0.55.0 is the release this backend targets: it contains the
request-handling fixes we rely on (raw_path access logging, stricter
request-target/header handling, CLI validation) and it drops Python 3.10.
An unpinned or older uvicorn silently loses those behaviours, so keep the
direct dependency pinned and keep main.py on the public ``uvicorn.run`` API.

Run: python test_uvicorn_pin.py   (or: pytest test_uvicorn_pin.py)
"""
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIREMENTS = ROOT / "requirements.txt"


def _uvicorn_requirement() -> str:
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if re.match(r"uvicorn(?:\s|\[|==|>=|<=|~=|!=|>|<|$)", line):
            return line
    raise AssertionError("requirements.txt no longer lists uvicorn")


def test_uvicorn_is_pinned_and_launched_through_stable_api() -> None:
    requirement = _uvicorn_requirement()
    assert requirement == "uvicorn==0.55.0", (
        f"uvicorn must stay pinned to 0.55.0, found {requirement!r}"
    )

    # main.py is the only place this repo imports uvicorn. 0.55.0 keeps the
    # uvicorn.run(app_import_string, host=..., port=..., reload=...) contract,
    # so the startup call must keep using it rather than any private helper.
    tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
    run_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "run"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "uvicorn"
    ]
    assert len(run_calls) == 1, "expected exactly one uvicorn.run(...) call in main.py"
    kwargs = {keyword.arg for keyword in run_calls[0].keywords}
    assert {"host", "port", "reload"} <= kwargs


if __name__ == "__main__":
    test_uvicorn_is_pinned_and_launched_through_stable_api()
    print("OK")
