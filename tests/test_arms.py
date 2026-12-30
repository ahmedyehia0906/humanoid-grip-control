"""The lift must not depend on what an earlier robot did with the same scene."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v1"))
from arm_test import run  # noqa: E402


def test_the_lift_is_the_same_for_every_hold():
    jobs = [("real 5 ms", "V1 stiff"), ("real 5 ms", "V1 soft"), ("old test, 8 ms", "V1 stiff"), ("ideal", "V1 stiff"), ("real 5 ms", "V1 stiff")]
    rows = [run((3, "centred", *j)) for j in jobs]
    assert all(r["lifted"] for r in rows)
    assert len({r["est_mass"] for r in rows}) == 1
    assert rows[0] == rows[-1]
