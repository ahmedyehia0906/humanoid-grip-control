import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from harness import BoxCarry  # noqa: E402


def test_one_kg_carry_succeeds():
    assert BoxCarry().run(mass=1.0, mu=1.0, seed=1)["success"]
