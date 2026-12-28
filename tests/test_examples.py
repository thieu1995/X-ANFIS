"""Run every example as a script so missing imports and outdated APIs fail CI."""

from pathlib import Path
import re
import runpy

import pytest

import xanfis


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("exam_*.py"))
README_CODES = re.findall(
    r"^```python\n(.*?)^```", (ROOT / "README.md").read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL
)


@pytest.mark.parametrize("script", EXAMPLES, ids=[path.stem for path in EXAMPLES])
def test_examples(script, capsys):
    runpy.run_path(str(script), run_name="__main__")
    output = capsys.readouterr().out.lower()
    assert output and "nan" not in output and "inf" not in output


def test_readme_estimator_coverage():
    estimators = {name for name in xanfis.__all__ if name.endswith(("Classifier", "Regressor"))}
    instantiated = set(re.findall(r"\b(\w+(?:Classifier|Regressor))\(", "\n".join(README_CODES)))
    assert estimators <= instantiated


@pytest.mark.parametrize("code", README_CODES, ids=[f"example-{i + 1}" for i in range(len(README_CODES))])
def test_readme(code, capsys):
    exec(compile(code, "README.md", "exec"), {})
    output = capsys.readouterr().out.lower()
    assert output and "nan" not in output and "inf" not in output
