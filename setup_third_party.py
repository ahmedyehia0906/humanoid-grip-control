"""Clone the external code (policy, motion, robot model) at a fixed commit. It has no licence, so it is not copied here."""
import subprocess
from pathlib import Path

URL = "https://github.com/Cybercal/HOIC-baseline"
COMMIT = "22ab632762d55bdad4f6b0ca7c9279999bb18998"
DEST = Path(__file__).resolve().parent / "third_party" / "HOIC-baseline"

if not DEST.exists():
    subprocess.run(["git", "clone", URL, str(DEST)], check=True)
subprocess.run(["git", "-C", str(DEST), "checkout", COMMIT], check=True)
