"""Run every example as a script so missing imports and outdated APIs fail CI."""

from pathlib import Path
import runpy

import pytest


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("exam_*.py"))


@pytest.mark.parametrize("script", EXAMPLES, ids=[path.stem for path in EXAMPLES])
def test_examples(script, capsys):
    runpy.run_path(str(script), run_name="__main__")
    output = capsys.readouterr().out.lower()
    assert output and "nan" not in output and "inf" not in output


def test_readme(capsys):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    code = readme.split("```python\n", 1)[1].split("```", 1)[0]
    exec(compile(code, "README.md", "exec"), {})
    assert "F1S" in capsys.readouterr().out
