"""Exercise the documented public import paths in source and wheel checks."""

import importlib.util
import re
import runpy
from pathlib import Path

import pytest

import chronofy
from chronofy import temporal
from chronofy.decay.base import DecayFunction
from chronofy.models import TemporalFact

ROOT = Path(__file__).resolve().parents[1]


def test_temporal_exports_share_existing_constructors() -> None:
    assert TemporalFact is chronofy.TemporalFact
    assert DecayFunction is chronofy.DecayFunction
    for name in temporal.__all__:
        assert name in chronofy.__all__
        assert getattr(chronofy, name) is getattr(temporal, name)
    assert isinstance(chronofy.TTLDecay(None), DecayFunction)


def test_readme_walkthrough() -> None:
    """The reference sections build on the quick start and earlier examples."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^```python\r?\n(.*?)^```", text, re.M | re.S)
    assert blocks and "TTLDecay" in text
    namespace = {"__name__": "walkthrough"}
    for index, code in enumerate(blocks, 1):
        if "from chronofy.sl " in code and importlib.util.find_spec("jsonld_ex") is None:
            continue
        exec(compile(code, f"README.md block {index}", "exec"), namespace)


@pytest.mark.parametrize("name", ["curves", "versions", "survival", "hazards"])
def test_temporal_example(name: str) -> None:
    runpy.run_path(str(ROOT / "examples" / "temporal" / f"{name}.py"), run_name="__main__")


@pytest.mark.parametrize("page", ["README", "survival", "hazards"])
def test_temporal_guide(page: str) -> None:
    guide = ROOT / "docs/temporal" / f"{page}.md"
    blocks = re.findall(r"^```python\r?\n(.*?)^```", guide.read_text(encoding="utf-8"), re.M | re.S)
    assert blocks
    for index, code in enumerate(blocks, 1):
        exec(compile(code, f"{page}.md block {index}", "exec"), {"__name__": "example"})
