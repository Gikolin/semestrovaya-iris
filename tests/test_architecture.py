import ast
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("layer", ["domain", "services"])
def test_inner_layers_have_no_framework_imports(layer: str) -> None:
    for path in (Path("src/app") / layer).glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"Use explicit imports: {path}"
                modules = [node.module or ""]
            for module in modules:
                allowed_domain = module.startswith("app.domain.")
                assert (
                    module.split(".")[0] in sys.stdlib_module_names or allowed_domain
                ), f"Invalid dependency in {path}: {module}"


def test_web_does_not_import_inference_model() -> None:
    for path in Path("src/app/web").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module not in {
                    "app.infrastructure.ml_model",
                    "app.api.main",
                }
                assert not (node.module or "").startswith("sklearn")
