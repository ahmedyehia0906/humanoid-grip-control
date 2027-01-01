"""The control panel: who can open it, and the Stop button."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "v1"), str(ROOT / "src")]


@pytest.mark.skipif(not (ROOT / "models" / "walker" / "Walk.onnx").exists(), reason="run v1/get_walker.py first")
def test_panel_is_local_and_stop_works_during_a_lift():
    from gui import App
    app = App(port=8123, seed=300_000)
    try:
        assert app.server.get_host() == "127.0.0.1"                 # not open to the network
        robot, app.speed.value = app.task.robot, 8
        robot.walk_to, lift = lambda *a, **k: "arrived", robot.lift

        def press_stop_then_lift(i):
            app.stop = True
            return lift(i)

        robot.lift, app.busy = press_stop_then_lift, True
        app.run()
        assert app.lines[-1] == "**Stopped.**" and not app.busy
    finally:
        app.server.stop()
