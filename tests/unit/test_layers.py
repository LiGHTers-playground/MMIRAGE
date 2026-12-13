"""The package layers: core knows nothing of the runtime or the CLI, and so on.

Every import statement is checked, including function-local and
TYPE_CHECKING ones, so a cycle cannot hide behind a late import.
"""

import ast
import importlib.util
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"

IMPLEMENTATIONS = (
    "mmirage.core.process.processors.llm.llm_processor",
    "mmirage.core.process.processors.image_gen.image_gen_processor",
    "mmirage.core.process.processors.image_gen.sglang_server",
    "mmirage.core.process.processors.batch_api.batch_api_processor",
    "mmirage.core.process.processors.custom.custom_processor",
    "mmirage.core.process.batch.openai_adapter",
    "mmirage.core.process.batch.anthropic_adapter",
)
RULES = {
    "mmirage.core": ("mmirage.runtime", "mmirage.cli", "mmirage.cli_utils"),
    "mmirage.config": IMPLEMENTATIONS,
    "mmirage.runtime": ("mmirage.cli", "mmirage.cli_utils"),
}


def _imports(path: Path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                parts = path.relative_to(SRC).with_suffix("").parts
                package = ".".join(parts if parts[-1] == "__init__" else parts[:-1])
                package = package.removesuffix(".__init__")
                module = importlib.util.resolve_name("." * node.level + module, package)
            if module:
                yield module
                yield from (f"{module}.{alias.name}" for alias in node.names)


def _under(name: str, package: str) -> bool:
    return name == package or name.startswith(package + ".")


def test_relative_imports_are_resolved(tmp_path, monkeypatch):
    monkeypatch.setitem(_imports.__globals__, "SRC", tmp_path)
    path = tmp_path / "mmirage" / "core" / "example.py"
    path.parent.mkdir(parents=True)
    path.write_text("from ..runtime import worker\n")
    assert "mmirage.runtime.worker" in list(_imports(path))


@pytest.mark.parametrize("layer", RULES)
def test_layer_imports_nothing_above_it(layer):
    root = SRC.joinpath(*layer.split("."))
    # The old module paths are re-export shims and sit outside the layers.
    shims = (
        {"config.py", "loading.py", "utils.py"} if layer == "mmirage.config" else set()
    )
    violations = [
        f"{path.relative_to(SRC)} imports {name}"
        for path in sorted(root.rglob("*.py"))
        if path.name not in shims
        for name in _imports(path)
        if any(_under(name, forbidden) for forbidden in RULES[layer])
    ]
    assert violations == []
