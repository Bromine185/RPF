"""Local viewer. Listens on this computer only."""
import json, os, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing import get_context
import numpy as np
from .config import Labels
from .engine import LAYOUTS, LEVELS, PRESETS, SETTINGS, clean_name, layout_of, make_config, run_one
from .labels import local_density

_mp = get_context("spawn")


def _work(value, args):
    def progress(x):
        value.value = x
    run_one(*args, progress=progress)


def numbers(a):
    return [None if not np.isfinite(x) else round(float(x), 3) for x in a]


def make_handler(folder):
    job, lock = {}, threading.Lock()

    def status():
        p = job.get("process")
        if not p:
            return dict(state="idle")
        state = "running" if p.is_alive() else job.get("stopped") and "stopped" or ("done" if p.exitcode == 0 else "failed")
        return dict(state=state, name=job["name"], progress=job["value"].value)

    def start(b):
        ends = {e: {k: min(max(float(b[e][k]), 0), 5000) for k in SETTINGS} for e in ("left", "right")}
        if b["layout"] not in LAYOUTS:
            raise ValueError("unknown layout")
        gap, minutes = min(max(float(b["gap"]), .8), 12), min(max(float(b["minutes"]), .5), 15)
        name = clean_name(str(b["name"]))
        with lock:
            if status()["state"] == "running":
                raise ValueError("a simulation is already running")
            v = _mp.Value("d", 0.0)
            p = _mp.Process(target=_work, daemon=True, args=(
                v, (name, make_config(ends, int(b["seed"])), b["layout"], gap, minutes, folder)))
            job.clear(); job.update(process=p, value=v, name=name); p.start()
        return status()

    def runs():
        out = []
        for f in os.listdir(folder) if os.path.isdir(folder) else []:
            if f.endswith(".npz") and not f.endswith(".tmp.npz"):
                try:
                    d = np.load(os.path.join(folder, f))
                    out.append(dict(name=f[:-4], level=int(d["level"].max()), seconds=float(d["times"][-1]),
                                    when=os.path.getmtime(os.path.join(folder, f))))
                except Exception:
                    continue                     # unreadable or half-written file
        return sorted(out, key=lambda r: -r["when"])

    def info(d):
        meta = json.loads(str(d["meta"])); g = layout_of(meta)
        return dict(meta=meta, length=g.length, width=g.width, floor=g.floor.tolist(), walls=g.walls.tolist(),
                    parts=getattr(g, "parts", []),
                    times=numbers(d["times"]), level=d["level"].tolist(), waiting=d["waiting"].tolist(),
                    ptr=d["node_ptr"].tolist(),
                    **{k: numbers(d["label_" + k]) for k in ("peak_density", "patch_area", "patch_flow", "zone_density")})

    def people(d):
        """float32 rows: id, x, y, vx, vy, group size, direction, local density, levels (1 = ground)."""
        g, n, ptr = layout_of(json.loads(str(d["meta"]))), d["nodes"], d["node_ptr"]
        lv = d["levels"].astype(int) if "levels" in d else None
        rho = np.concatenate([local_density(n[a:b, :2].astype(float), g, levels=None if lv is None else lv[a:b]) for a, b in zip(ptr, ptr[1:])])
        return np.column_stack([d["track_id"], n, rho, np.ones(len(n)) if lv is None else lv]).astype("<f4").tobytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, kind="application/json", code=200):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store")):
                self.send_header(k, v)
            self.end_headers(); self.wfile.write(body)

        def local(self):
            """Refuse requests that other web pages might send here."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            origin = self.headers.get("Origin")
            ok = host in ("127.0.0.1", "localhost") and (not origin or origin.split("//")[-1] == self.headers.get("Host"))
            if not ok:
                self.send(dict(error="local use only"), code=403)
            return ok

        def do_GET(self):
            if not self.local():
                return
            try:
                parts = self.path.split("?")[0].strip("/").split("/")
                if parts == [""]:
                    with open(os.path.join(os.path.dirname(__file__), "viewer.html"), "rb") as f:
                        return self.send(f.read(), "text/html; charset=utf-8")
                if parts == ["api", "setup"]:
                    return self.send(dict(presets=PRESETS, levels=LEVELS, limits=vars(Labels()),
                                          settings={k: dict(range=v[0], text=v[2]) for k, v in SETTINGS.items()}))
                if parts == ["api", "runs"]:
                    return self.send(runs())
                if parts == ["api", "job"]:
                    return self.send(status())
                if len(parts) == 4 and parts[:2] == ["api", "run"] and parts[2] == clean_name(parts[2]):
                    path = os.path.join(folder, parts[2] + ".npz")
                    if os.path.exists(path):
                        d = np.load(path)
                        return self.send(info(d)) if parts[3] == "info" else self.send(people(d), "application/octet-stream")
                self.send(dict(error="not found"), code=404)
            except BrokenPipeError:
                pass
            except Exception as e:
                self.send(dict(error=str(e)), code=500)

        def do_POST(self):
            if not self.local():
                return
            try:
                body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 10000)) or "{}")
                if self.path == "/api/start":
                    return self.send(start(body))
                if self.path == "/api/stop":
                    with lock:
                        if status()["state"] == "running":
                            job["stopped"] = True; job["process"].terminate(); job["process"].join(2)
                    return self.send(status())
                self.send(dict(error="not found"), code=404)
            except (KeyError, ValueError, TypeError) as e:
                self.send(dict(error=str(e)), code=400)

    return Handler


def serve(folder, port=8765, browser=True):
    for p in range(port, port + 10):
        try:
            s = ThreadingHTTPServer(("127.0.0.1", p), make_handler(folder)); break
        except OSError:
            continue
    else:
        raise SystemExit(f"Ports {port} to {port + 9} are all busy. Try: ./crowd view --port 9000")
    url = f"http://127.0.0.1:{s.server_address[1]}"
    print(f"Viewer running at {url}\nPress Ctrl+C to stop.", flush=True)
    if browser:
        webbrowser.open(url)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
