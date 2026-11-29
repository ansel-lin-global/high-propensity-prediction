import pytest

from hp.demo import run


@pytest.fixture(scope="session")
def demo_loop(tmp_path_factory):
    """One full demo run, shared by the demo and agent tests (~20 s)."""
    return run(days=130, users=4000, out=tmp_path_factory.mktemp("demo") / "out", verbose=False)
