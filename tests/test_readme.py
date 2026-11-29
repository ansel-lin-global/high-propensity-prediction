import re
from pathlib import Path

import pytest

from hp import demo

README = Path(__file__).parent.parent / "README.md"


def test_readme_demo_excerpt_matches_a_fresh_run(tmp_path, capsys):
    # The README quotes the default run (150 days x 5,000 users, seed 0); ~20 s.
    demo.main(["--out", str(tmp_path / "out")])
    out = capsys.readouterr().out
    excerpt = re.search(r"<!-- demo-excerpt -->\n```text\n(.*?)```", README.read_text(), re.S)
    assert excerpt, "README has no demo excerpt"
    lines = excerpt.group(1).splitlines()
    assert lines
    missing = [line for line in lines if line not in out]
    if missing:
        pytest.fail("missing from a fresh run:\n" + "\n".join(missing) + "\n\nfull output:\n" + out)
