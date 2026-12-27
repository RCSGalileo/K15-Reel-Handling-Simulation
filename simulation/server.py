from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from jobs import Runner, BASE
import json, webbrowser, mimetypes, sys


class Handler(BaseHTTPRequestHandler):
    def send(self, data, typ="application/json", code=200, z=False):
        self.send_response(code)
        self.send_header("Content-Type", typ)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(data)))
        if z:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != host:
            return self.send_error(403)
        name = "index.html" if self.path == "/" else self.path[1:]
        if (
            "/" in name
            or "\\" in name
            or name.startswith(".")
            or not (BASE / "web" / name).is_file()
        ):
            return self.send_error(404)
        self.send(
            (BASE / "web" / name).read_bytes(),
            (mimetypes.guess_type(name)[0] or "application/octet-stream")
            + "; charset=utf-8",
        )

    def do_POST(self):
        if (
            self.headers.get("Host") != host
            or self.headers.get("Origin") != origin
            or self.headers.get("Content-Type") != "application/json"
        ):
            return self.send_error(403)
        try:
            n = int(self.headers["Content-Length"])
            if not 0 < n <= 2048:
                raise ValueError("参数过长")
            c = json.loads(self.rfile.read(n))
            k = c.get("key")
            if self.path == "/start":
                out = dict(key=runner.start(c))
            elif self.path == "/status":
                out = runner.status(k)
            elif self.path == "/result":
                return self.send(runner.result(k), z=True)
            elif self.path == "/cancel":
                runner.cancel(k)
                out = {}
            elif self.path == "/ping":
                out = dict(ok=True)
            else:
                return self.send_error(404)
            self.send(json.dumps(out).encode())
        except (ValueError, TypeError, KeyError, AttributeError, OSError) as e:
            self.send(json.dumps(dict(error=str(e))).encode(), code=400)


if __name__ == "__main__":
    runner = Runner()
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        host = "127.0.0.1:" + str(http.server_port)
        origin = "http://" + host
        print(origin, flush=True)
        if "--test" not in sys.argv:
            webbrowser.open(origin)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            runner.close()
