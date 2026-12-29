"""Download NVIDIA's two G1 walking policies into models/walker (NVIDIA Open Model License; not part of this repo)."""
import hashlib
import urllib.request
from pathlib import Path

URL = ("https://media.githubusercontent.com/media/NVlabs/GR00T-WholeBodyControl/main/decoupled_wbc/sim2mujoco/"
       "resources/robots/g1/policy/GR00T-WholeBodyControl-{}.onnx")
SHA256 = {"Balance": "f645da599d4ca3d29ed273c8f4712620bb680d34977469ca3aeabe5bb9631c18",
          "Walk": "7c82255b6905ffcc4468fa7f8ddcf7b70db168cf1042107ccab887cb6a8e5407"}

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "models" / "walker"
    out.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA256.items():
        data = urllib.request.urlopen(URL.format(name)).read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"{name}: unexpected file, NVIDIA may have changed it")
        (out / f"{name}.onnx").write_bytes(data)
        print("saved", out / f"{name}.onnx")
