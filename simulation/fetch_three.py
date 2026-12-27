"""Fetch the optional, pinned browser dependency. Never downloads model assets."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

digest = "170c6789f43217c96b3170f4b42fafe135de7f7cd48497a4218f9757ee1d49fa"
path = Path(__file__).resolve().parent / "web/three.min.js"
if __name__ == "__main__":
    with urlopen("https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js", timeout=30) as response:
        data = response.read()
    if sha256(data).hexdigest() != digest:
        raise SystemExit("Unexpected Three.js checksum. No file written.")
    path.write_bytes(data)
    print("Three.js r160 verified")
