"""Cross-compile the optional Windows x64 extension against the MuJoCo 4.2.0 ABI."""

from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import mujoco

if mujoco.__version__ != "4.2.0":
    raise RuntimeError("Use MuJoCo 4.2.0 headers")
prefix = "x86_64-w64-mingw32-"
compiler = shutil.which(prefix + "g++-posix") or shutil.which(prefix + "g++")
if not compiler:
    raise SystemExit("Install a MinGW-w64 x86_64 toolchain")
sources = ["balance.cpp", "reach_fine.cpp"]
symbols = sorted(
    set(
        re.findall(
            r"\b(?:mj|mju)_\w+\b", "\n".join(Path(f).read_text() for f in sources)
        )
    )
)
with tempfile.TemporaryDirectory() as tmp:
    exports = Path(tmp) / "mj.def"
    lib = Path(tmp) / "mj.a"
    exports.write_text("LIBRARY mujoco.dll\nEXPORTS\n" + "\n".join(symbols) + "\n")
    subprocess.run([prefix + "dlltool", "-d", exports, "-l", lib], check=True)
    subprocess.run(
        [
            compiler,
            "-O3",
            "-std=c++17",
            "-shared",
            "-static",
            "-s",
            "-Wl,--export-all-symbols",
            "-I" + str(Path(mujoco.__file__).parent / "include"),
            *sources,
            lib,
            "-o",
            "solver64.dll",
        ],
        check=True,
    )
