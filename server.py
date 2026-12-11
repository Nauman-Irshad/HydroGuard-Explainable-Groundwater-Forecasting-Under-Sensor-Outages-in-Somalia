"""Local-only HydroGuard UI/API. Executes trusted repository notebook code, never user code."""
import contextlib
import io
import json
import os
import re
import tempfile
import threading
from pathlib import Path
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parent
LOCK = threading.Lock()
MAX_BODY = 3_000_000
ALLOWED = {"index.html", "web/app.js", "web/data.js", "assets/workflow.png",
           "HydroGuard_Somalia.ipynb", "results/synthetic_forecasts.csv"}

def benchmark(mode, csv_text=None, confirmed=False):
    import pandas as pd
    import numpy as np
    if mode not in {"synthetic_test", "user_csv"}:
        raise ValueError("Invalid mode.")
    if mode == "user_csv":
        if not confirmed or not isinstance(csv_text, str) or not csv_text.strip():
            raise ValueError("Upload a CSV and confirm metadata.")
        if len(csv_text.encode()) > 2_000_000:
            raise ValueError("CSV exceeds 2 MB.")
        frame = pd.read_csv(io.StringIO(csv_text))
        if list(frame.columns) != ["date", "depth_m"]:
            raise ValueError("Use exactly two columns: date,depth_m.")
        if len(frame) > (2500 if os.environ.get("RENDER") else 12000):
            raise ValueError("CSV exceeds the server row limit (2,500 hosted; 12,000 local).")
        dates = pd.to_datetime(frame.date, errors="coerce", utc=True)
        if dates.isna().any():
            raise ValueError("Invalid date value.")
        if (dates.max() - dates.min()).days > (2500 if os.environ.get("RENDER") else 12000):
            raise ValueError("Date span exceeds server limit (2,500 hosted; 12,000 local).")
        # Guard against silent coercion of unexpected textual values.
        values = pd.to_numeric(frame.depth_m, errors="coerce")
        if (frame.depth_m.notna() & values.isna()).any():
            raise ValueError("Depth values must be numeric or blank.")
    nb = json.loads((ROOT / "HydroGuard_Somalia.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    if len(cells) != 18:
        raise RuntimeError("Unexpected notebook version.")
    with tempfile.TemporaryDirectory(prefix="hydroguard-") as tmp:
        path = Path(tmp) / "station.csv"
        ns = {"__name__": "__main__"}
        def run(i):
            exec(compile(cells[i-1], f"notebook_cell_{i}", "exec"), ns)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            # Cell 1 creates an output directory; suppress plotting/display later.
            run(1)
            ns["OUT"] = Path(tmp)
            run(2)
            ns["display"] = lambda *args, **kwargs: None
            ns["DATA_MODE"] = "real" if mode == "user_csv" else "synthetic_test"
            ns["USE_NASA_POWER"] = False
            if mode == "user_csv":
                path.write_text(csv_text, encoding="utf-8")
                ns.update(DATA_PATH=str(path), DATE_COL="date", VALUE_COL="depth_m",
                          METADATA_CONFIRMED=True, VALUE_KIND="depth_m", UNIT_TO_METERS=1.0,
                          STATION_ID="USER_PROVIDED_STATION")
            for i in (3,4,5,7,8,9,10,11,12,15):
                run(i)
            ns["plt"].close("all")
        def records(df):
            return json.loads(df.to_json(orient="records", date_format="iso"))
        m = records(ns["metrics"])
        grouped = {}
        columns = ["issue_date", "target_date", "observed", "predicted",
                   "lower", "upper", "event", "alert"]
        for (s,h,model), g in ns["predictions"].groupby(["scenario","horizon","model"], sort=False):
            g = g[columns].copy()
            for col in ("issue_date","target_date"):
                g[col] = pd.to_datetime(g[col]).dt.strftime("%Y-%m-%d")
            grouped[f"{s}|{h}|{model}"] = json.loads(g.to_json(orient="values"))
        history = [[d.strftime("%Y-%m-%d"), float(v) if np.isfinite(v) else None]
                   for d,v in ns["y"].items()]
        return {"mode":mode, "station":str(ns["station_label"]), "threshold":float(ns["threshold"]),
                "metrics":m, "forecasts":grouped, "history":history,
                "importance":records(ns["importance"]),
                "related":records(pd.read_csv(ROOT/"results/related_work.csv"))}

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)
    def send_json(self, obj, status=200):
        raw = json.dumps(obj, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self):
        route = urlsplit(self.path).path
        if route == "/api/health":
            return self.send_json({"service":"hydroguard","status":"ready"})
        if route == "/":
            self.path = "/index.html"
        if self.path.split("?")[0].lstrip("/") not in ALLOWED:
            return self.send_error(404)
        return super().do_GET()
    def do_POST(self):
        if urlsplit(self.path).path != "/api/run":
            return self.send_json({"error":"Not found"},404)
        # Reject cross-origin form submissions and oversized requests.
        if self.headers.get("Content-Type","").split(";")[0] != "application/json":
            return self.send_json({"error":"JSON required"},415)
        origin = self.headers.get("Origin")
        if origin and origin not in {"http://"+self.headers.get("Host",""), "https://"+self.headers.get("Host","")}:
            return self.send_json({"error":"Cross-origin request rejected"},403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                return self.send_json({"error":"Invalid request size"},413)
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("JSON object required.")
        except (ValueError, TypeError):
            return self.send_json({"error":"Invalid JSON"},400)
        if not LOCK.acquire(blocking=False):
            return self.send_json({"error":"A training run is already active."},409)
        try:
            self.send_json(benchmark(body.get("mode"),body.get("csv"),body.get("confirmed") is True))
        except (ValueError, KeyError) as e:
            self.send_json({"error":str(e)},400)
        except Exception:
            self.send_json({"error":"Training failed. Inspect the notebook and local server environment."},500)
        finally:
            LOCK.release()

if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--port",type=int,default=int(os.environ.get("PORT","8000")))
    p.add_argument("--host",default="127.0.0.1")
    args=p.parse_args()
    print(f"HydroGuard: http://127.0.0.1:{args.port}")
    ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()
