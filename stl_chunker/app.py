"""stl-app  ->  the whole pipeline in a browser page. It runs on this computer only."""
import argparse
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import mesh, plan, source
from .cura import CuraError, Profile

PAGE = Path(__file__).with_name("app.html")
PORT = 8377
SIMPLE = {   # choices on the page -> Cura settings
    "supports": {"tree": {"support_enable": "true", "support_structure": "tree"},
                 "normal": {"support_enable": "true", "support_structure": "normal"},
                 "off": {"support_enable": "false"}},
    "adhesion": {k: {"adhesion_type": k} for k in ("none", "skirt", "brim", "raft")}}


def number(value, name, low, high):
    try:
        n = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None
    if not low <= n <= high:
        raise ValueError(f"{name} must be between {low:g} and {high:g}")
    return n


def command(model, out, o):
    """The stl-chunker command for the options chosen on the page."""
    size = [number(v, "Largest part", 41, 2000) for v in o.get("size", (200, 200, 230))]
    if len(size) != 3:
        raise ValueError("Largest part needs a width, depth and height")
    args = [str(model), f"--out={out}", "--size=" + "x".join(f"{n:g}" for n in size),
            f"--scale={number(o.get('scale', 1), 'Scale', 1e-6, 1e6)!r}",
            f"--thicken={number(o.get('thicken') or 0, 'Added wall', 0, 50):g}",
            f"--clearance={number(o.get('clearance', 0.2), 'Dowel gap', 0, 2):g}",
            f"--detail={number(o.get('detail', 0.05), 'Simplify', 0, 5):g}",
            f"--jobs={int(number(o.get('jobs', 2), 'Parts sliced at once', 1, 16))}"]
    for cut in o.get("cuts", []):
        plan.parse_cut(cut)
        args.append(f"--cut={cut}")
    settings = {}
    for key, choices in SIMPLE.items():
        settings.update(choices.get(o.get(key), {}))
    if o.get("infill") not in (None, ""):
        settings["infill_sparse_density"] = f"{number(o['infill'], 'Infill', 0, 100):g}"
    if o.get("layer") not in (None, ""):
        settings["layer_height"] = f"{number(o['layer'], 'Layer height', 0.04, 1):g}"
    for line in str(o.get("settings", "")).splitlines():
        if line.strip():
            key, eq, value = line.partition("=")
            if not eq or not re.fullmatch(r"\w+", key.strip()):
                raise ValueError(f"Cura setting {line.strip()!r} must look like key=value")
            settings[key.strip()] = value.strip()
    args += [f"--set={k}={v}" for k, v in settings.items()]
    if o.get("printer"):
        args.append(f"--printer={o['printer']}")
    if o.get("plan_only"):
        args.append("--plan-only")
    if not o.get("watch", True):
        args.append("--no-watch")
    return [sys.executable, "-m", "stl_chunker.cli", *args]


class Task:
    """One piece of background work. Only one runs at a time: meshes and slicing fill the memory."""

    def __init__(self, kind, work):
        self.kind, self.log, self.status = kind, [], "running"
        self.result = self.error = self.process = None
        self.cancelled = False
        self.began, self.ended = time.time(), None
        self.thread = threading.Thread(target=self._go, args=(work,), daemon=True)

    def _go(self, work):
        try:
            self.result = work(self)
            status = "done"
        except source.Choose as many:
            self.result = {"options": [{"label": a, "ref": b} for a, b in many.options]}
            status = "choose"
        except (source.SourceError, mesh.MeshError, CuraError, ValueError, OSError) as err:
            status, self.error = "failed", str(err)
        except MemoryError:
            status, self.error = "failed", "The computer ran out of memory. Close other programs and try again."
        except Exception as err:   # the page must never wait for a task that has died
            status, self.error = "failed", f"Unexpected problem: {type(err).__name__}: {err}"
        self.ended = time.time()
        self.status = "cancelled" if self.cancelled and status == "failed" else status

    def say(self, line):
        if self.log and line.startswith("Downloaded ") and self.log[-1].startswith("Downloaded "):
            self.log[-1] = line
        else:
            self.log.append(line)

    def cancel(self):
        self.cancelled = True
        if self.process and self.process.poll() is None:
            if os.name == "nt":   # the slicer runs as a child of the child
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.process.pid)], capture_output=True)
            else:
                self.process.kill()

    def view(self):
        return {"kind": self.kind, "status": self.status, "log": self.log[-400:], "result": self.result,
                "error": self.error, "seconds": (self.ended or time.time()) - self.began}


class App:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.models = self.root / "models"
        self.models.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.task = self.model = None
        self.shape = b""

    # ---- opening a model
    def start(self, kind, work):
        with self.lock:
            if self.task and self.task.status == "running":
                raise ValueError("Something is still running. Wait for it, or cancel it first.")
            self.task = Task(kind, work)
            self.task.thread.start()

    def open(self, text):
        def work(task):
            path = source.fetch(text, self.models, task.say, lambda: task.cancelled)
            task.say(f"Reading {path.name}")
            v, f = mesh.read(path)
            if not len(f):
                raise mesh.MeshError(f"{path.name} contains no triangles")
            if not np.isfinite(v).all():
                raise mesh.MeshError(f"{path.name} contains invalid coordinates")
            if task.cancelled:
                raise ValueError("cancelled")
            shape = mesh.outline(v, f).tobytes()
            info = {"path": str(path), "name": path.name, "size": (v.max(0) - v.min(0)).tolist(),
                    "triangles": len(f), "id": f"{time.time_ns()}"}
            self.shape, self.model = shape, info
            return info
        self.start("open", work)

    # ---- cutting and slicing
    def run(self, options):
        if not self.model:
            raise ValueError("Open a model first")
        model, out = Path(self.model["path"]), None
        stem = source.clean(model.stem)
        n = 1
        while out is None:   # sliced results took hours, so they are never written over
            folder = self.root / (f"{stem}_print" if n == 1 else f"{stem}-{n}_print")
            if not any((folder / "gcode").glob("*.gcode")):
                out = folder
            n += 1
        args = command(model, out, options)

        def work(task):
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
            (out / "plan.json").unlink(missing_ok=True)
            task.process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                            stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
            if task.cancelled:
                task.cancel()
            with task.process.stdout as lines:
                for line in lines:
                    if line.strip():
                        task.say(line.rstrip())
            code = task.process.wait()
            finished = any(line.startswith("Done in ") for line in task.log)
            if task.cancelled and not finished:
                for old in (out / "gcode").glob("*.gcode"):
                    old.unlink()   # half-written files must not reach the printer
                raise ValueError("Cancelled")
            if not finished:
                why = next((x for x in task.log if x.startswith("Stopped: ")), task.log[-1] if task.log else "")
                raise ValueError(why.removeprefix("Stopped: ") or f"The run ended with code {code}")
            result = self.summary(out)
            if code:
                result["alarm"] = task.log[-1]
            return result
        self.start("run", work)

    def summary(self, folder):
        data = json.loads((folder / "plan.json").read_text())
        rows = [{k: r[k] for k in ("name", "size", "side", "warn", "seconds", "grams") if k in r} for r in data["parts"]]
        return {"folder": folder.name, "path": str(folder), "model": data["model"], "size": data["size"],
                "parts": rows, "notes": data["notes"], "joints": sum(len(s["pairs"]) for s in data["steps"]),
                "sliced": bool(rows) and all("seconds" in r for r in rows),
                "watch": (folder / "watch.html").exists(), "when": (folder / "plan.json").stat().st_mtime}

    def earlier(self):
        out = []
        for f in self.root.glob("*_print/plan.json"):
            try:
                if (f.parent / "assembly.html").exists():
                    out.append(self.summary(f.parent))
            except (OSError, ValueError, KeyError):
                continue   # an unfinished run
        return sorted(out, key=lambda r: -r["when"])[:30]

    def setup(self):
        try:
            p = Profile()
            get = lambda k: p.get(k)
            return {"printer": p.printer, "printers": p.printers,
                    "bed": [float(get(f"machine_{k}")) for k in ("width", "depth", "height")],
                    "layer": get("layer_height"), "infill": get("infill_sparse_density"),
                    "supports": get("support_enable"), "adhesion": get("adhesion_type"), "root": str(self.root)}
        except (CuraError, OSError, KeyError, ValueError) as err:
            return {"error": str(err), "printers": [], "bed": [220, 220, 250], "root": str(self.root)}

    def inside(self, name):
        """A path below the results folder, or None. Nothing else on the computer can be read."""
        path = (self.root / name).resolve()
        return path if path.is_relative_to(self.root) and path != self.root else None


class Handler(BaseHTTPRequestHandler):
    app = None
    protocol_version = "HTTP/1.1"
    timeout = 60

    def log_message(self, *_):
        pass

    def allowed(self):
        """Refuse other websites: a page on the internet must not drive this program through the browser."""
        port = self.server.server_address[1]
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return False
        if self.command == "POST":
            return self.headers.get("X-Stl-App") == "1"   # other sites cannot send this without permission
        return self.headers.get("Sec-Fetch-Site") != "cross-site" or self.headers.get("Sec-Fetch-Mode") == "navigate"

    def reply(self, body, kind="application/json", status=200):
        if kind == "application/json":
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        if not self.allowed():
            return self.reply({"error": "refused"}, status=403)
        if url.path == "/":
            return self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        if url.path == "/api/state":
            task = self.app.task
            return self.reply({"app": "stl-app", "task": task and task.view(), "model": self.app.model})
        if url.path == "/api/setup":
            return self.reply({**self.app.setup(), "earlier": self.app.earlier()})
        if url.path == "/api/shape":
            return self.reply(self.app.shape, "application/octet-stream")
        if url.path.startswith("/files/"):
            path = self.app.inside(urllib.parse.unquote(url.path[7:]))
            if path and path.is_file():
                return self.send_file(path)
        self.reply({"error": "not found"}, status=404)

    def send_file(self, path):
        kind = {".gcode": "application/octet-stream", ".js": "text/javascript", ".html": "text/html; charset=utf-8",
                ".stl": "application/octet-stream"}.get(path.suffix) or mimetypes.guess_type(path)[0] or "application/octet-stream"
        with open(path, "rb") as f:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(os.fstat(f.fileno()).st_size))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            shutil.copyfileobj(f, self.wfile, 1 << 20)

    def skip(self, length):
        """Read what is left of a refused request. Windows drops our answer if the sender is cut off."""
        while length > 0 and (block := self.rfile.read(min(length, 1 << 20))):
            length -= len(block)

    def do_POST(self):
        url = urllib.parse.urlsplit(self.path)
        if not self.allowed():
            self.close_connection = True
            self.skip(min(int(self.headers.get("Content-Length") or 0), 1 << 20))
            return self.reply({"error": "refused"}, status=403)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if url.path == "/api/upload":
                return self.upload(length, urllib.parse.parse_qs(url.query).get("name", ["model"])[0])
            if length > 1_000_000:
                self.close_connection = True
                raise ValueError("The request is too large")
            body = json.loads(self.rfile.read(length) or b"{}")
            if url.path == "/api/open":
                self.app.open(body.get("text", ""))
            elif url.path == "/api/run":
                self.app.run(body)
            elif url.path == "/api/cancel":
                if self.app.task:
                    self.app.task.cancel()
            elif url.path == "/api/folder":
                folder = self.app.inside(body.get("folder", ""))
                if folder and folder.is_dir() and hasattr(os, "startfile"):
                    os.startfile(folder)
            else:
                return self.reply({"error": "not found"}, status=404)
            self.reply({"ok": True})
        except (ValueError, TypeError, AttributeError, OSError) as err:
            self.reply({"error": str(err)}, status=400)

    def upload(self, length, name):
        self.close_connection = True
        name = Path(name.replace("\\", "/")).name
        suffix = Path(name).suffix.lower()
        why = None
        if suffix not in source.MODELS + (".zip",):
            why = f"{name} is not a 3D model this can read"
        elif not 0 < length <= min(source.LIMIT, shutil.disk_usage(self.app.models).free - 2**30):
            why = "The file is empty, or too large for the free disk space or the 4 GB limit"
        elif self.app.task and self.app.task.status == "running":
            why = "Something is still running. Wait for it, or cancel it first."
        if why:
            self.skip(length)
            raise ValueError(why)
        target = source.unused(self.app.models / (source.clean(Path(name).stem) + suffix))
        left = length
        try:
            with open(target, "xb") as f:
                while left and (block := self.rfile.read(min(left, 1 << 20))):
                    f.write(block)
                    left -= len(block)
            if left:
                raise ValueError("The file did not arrive completely")
            self.app.open(str(target))
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        self.reply({"ok": True})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False   # on Windows, reuse would let two programs share the port

    def handle_error(self, request, address):
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):   # a closed tab is normal
            super().handle_error(request, address)


def serve(root, port=PORT):
    handler = type("AppHandler", (Handler,), {"app": App(root)})
    return Server(("127.0.0.1", port), handler)


def running(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=2) as r:
            return json.load(r).get("app") == "stl-app"
    except (OSError, ValueError, AttributeError):
        return False


def main(argv=None):
    p = argparse.ArgumentParser(prog="stl-app", description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("prints"), help="where models and results go (default: prints)")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--no-browser", action="store_true", help="do not open the page")
    a = p.parse_args(argv)
    show = (lambda url: None) if a.no_browser else webbrowser.open
    try:
        server = serve(a.folder, a.port)
    except OSError:
        if running(a.port):
            print("stl-app is already running")
            return show(f"http://127.0.0.1:{a.port}/")
        server = serve(a.folder, 0)   # another program has the port
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"stl-app is at {url}\nKeep this window open while you use it. Close it to stop.", flush=True)
    show(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        task = server.RequestHandlerClass.app.task
        if task and task.status == "running":
            task.cancel()
        server.server_close()


if __name__ == "__main__":
    main()
