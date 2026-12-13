"""Print the single-source package version without importing the package."""

from __future__ import annotations

import ast
from pathlib import Path

INIT = Path(__file__).resolve().parents[1] / "src" / "opentrace_ml" / "__init__.py"


def project_version() -> str:
    for node in ast.parse(INIT.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise RuntimeError(f"__version__ not found in {INIT}")


if __name__ == "__main__":
    print(project_version())
