"""Single-owner, cancellable local compute session for the desktop and web viewers."""

import atexit, json, gzip, subprocess, sys, os, tempfile, signal, secrets, time, threading
from pathlib import Path
if __package__:
    from .geometry import invalid
else:
    from geometry import invalid

BASE = Path(__file__).resolve().parent


def check(c):
    t = c["t"]
    err = invalid(t)
    if err:
        raise ValueError(err)
    sc, u, p, m, l, i = (c[k] for k in ("scope", "u", "p", "mode", "l", "i"))
    if (
        sc not in ("all", "post", "one")
        or u not in ("ac", "ad", "bc", "bd")
        or m not in ("empty", "random")
        or any(type(j) != int for j in (p, l, i))
        or not 1 <= p <= 5
        or l not in ((1, 5 if u[1] == "c" else 6) if p == 3 else (2, 3, 4))
        or not 1 <= i <= (23 if p == 3 else 42)
    ):
        raise ValueError("任务参数无效")
    return dict(t=t, scope=sc, u=u, p=p, mode=m, l=l, i=i)


class Runner:
    def __init__(self):
        self.proc = None
        self.lock = threading.RLock()
        self.tmp = tempfile.TemporaryDirectory(prefix="k15-")
        self.home = Path(self.tmp.name)
        self.token = ""
        self.state = {}
        atexit.register(self.close)

    def start(self, c):
        c = check(c)
        with self.lock:
            if self.proc and self.proc.poll() is None:
                raise ValueError("已有任务正在计算")
            self.cancel(self.token)
            self.token = secrets.token_hex(12)
            self.folder = self.home / self.token
            self.state = dict(
                step="启动求解器",
                done=0,
                passed=0,
                total={"one": 1, "post": 46 if c["p"] == 3 else 126, "all": 4400}[
                    c["scope"]
                ],
                seconds=0,
            )
            env = dict(
                os.environ,
                K15_TRIALS=self.tmp.name,
                PYTHONUTF8="1",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            cmd = [
                sys.executable,
                "-u",
                "compute.py",
                json.dumps(
                    dict(name=self.token, workers=min(6, os.cpu_count() or 1), **c)
                ),
            ]
            self.proc = subprocess.Popen(
                cmd,
                cwd=BASE,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            threading.Thread(
                target=self.read, args=(self.proc, self.token), daemon=True
            ).start()
            return self.token

    def read(self, proc, key):
        with open(self.home / (key + ".log"), "wb") as f:
            for line in proc.stdout:
                f.write(line)
                if line.startswith(b"@"):
                    with self.lock:
                        if self.token == key:
                            self.state = json.loads(line[1:])
        rc = proc.wait()
        with self.lock:
            if self.token != key:
                return
            if rc or not (self.folder / "result.gz").exists():
                (BASE / "solver-error.log").write_bytes(
                    (self.home / (key + ".log")).read_bytes()
                )
                self.state.update(error="计算失败，详见 solver-error.log")
            else:
                self.state.update(ready=True)

    def status(self, key):
        with self.lock:
            if not key or key != self.token:
                raise ValueError("任务已失效")
            return self.state.copy()

    def result(self, key):
        with self.lock:
            if not self.status(key).get("ready"):
                raise ValueError("计算尚未完成")
            return (self.folder / "result.gz").read_bytes()

    def cancel(self, key):
        with self.lock:
            if not key or key != self.token:
                return
            self.token = ""
            p = self.proc
            if p and p.poll() is None:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(p.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                else:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                p.wait(timeout=10)
            self.proc = None
            import shutil

            shutil.rmtree(self.folder, ignore_errors=True)

    def close(self):
        self.cancel(self.token)
        self.tmp.cleanup()
