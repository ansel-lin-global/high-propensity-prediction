import platform
import re
import sys
from pathlib import Path

import pytest

from hp import demo

README = Path(__file__).parent.parent / "README.md"
# The README excerpt comes from CI. CatBoost's scores differ slightly between CPU
# architectures, so elsewhere the winning algorithm and the exact days can change.
EXACT = sys.platform == "linux" and platform.machine() == "x86_64"


def template(line: str) -> str:
    """The decision without the numbers, dates or algorithm names."""
    line = re.sub(r"catboost|lightgbm|xgboost", "ALG", line)
    return re.sub(r"\d", "0", line)


def test_readme_demo_excerpt_matches_a_fresh_run(tmp_path, capsys):
    # The README quotes the default run (150 days x 5,000 users, seed 0); ~20 s.
    demo.main(["--out", str(tmp_path / "out")])
    out = capsys.readouterr().out.splitlines()
    excerpt = re.search(r"<!-- demo-excerpt -->\n```text\n(.*?)```", README.read_text(), re.S)
    assert excerpt, "README has no demo excerpt"
    lines = excerpt.group(1).splitlines()
    assert lines

    if EXACT:
        missing = [line for line in lines if line not in out]
    else:
        remaining = iter(template(line) for line in out)
        missing = [line for line in lines if template(line) not in remaining]
    if missing:
        pytest.fail(
            "missing from a fresh run:\n"
            + "\n".join(missing)
            + "\n\nfull output:\n"
            + "\n".join(out)
        )
