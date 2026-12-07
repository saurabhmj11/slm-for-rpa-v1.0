"""Integration check for the assistant the platform will call: start assistant/app.py on a spare port, wait until the
model is loaded, send a few real requests the way the platform does (OpenAI-style POST /v1/chat/completions), check
every reply carries the machine-readable result (ooa.result: status flow / question / no_flow, the flow as JSON, the
checker's verdict), check the version route and the bearer-token guard, print the time per request, stop the app.

    python training/local/integration_check.py [--port 8799] [--fake-model] [--requests 3]

Standard library only. Exit 0 = the endpoint works end to end (a request that gets no flow is reported, not a
failure: that is a model score, not an integration problem). Writes integration_check.json next to --out."""
import argparse, json, os, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA = HERE.parent.parent
TOKEN = "integration-check-token"
REQUESTS = ["Every morning read the unread emails, save the PDF attachments to D:\\Invoices and send me a summary.",
            "Read the sales CSV, keep the rows where the amount is more than 50000 and write them to a new Excel file.",
            "Move every file older than 30 days from C:\\Reports to C:\\Archive and log how many were moved."]


def call(port, path, body=None, token=TOKEN, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST" if body is not None else "GET",
                                 data=None if body is None else json.dumps(body).encode())
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
        return None, {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(RPA))
    ap.add_argument("--platform", default="")
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--fake-model", action="store_true")
    ap.add_argument("--requests", type=int, default=3)
    ap.add_argument("--load-minutes", type=float, default=10)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    rpa = Path(a.rpa).resolve()
    platform = Path(a.platform) if a.platform else rpa / "platform"
    out = Path(a.out) if a.out else rpa / "local_run" / "integration_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", str(rpa / "assistant" / "app.py"), "--platform", str(platform), "--port", str(a.port),
           "--data-dir", str(out.parent / "integration_data")]
    if a.fake_model:
        cmd.append("--fake-model")
    else:
        cmd += ["--model-dir", str(rpa / "nanochat_base"), "--nanochat", str(rpa / "nanochat")]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", OOA_ASSISTANT_TOKEN=TOKEN)
    log_f = out.with_suffix(".log")
    report = {"ok": False, "checks": [], "requests": []}

    def check(name, ok, detail=""):
        report["checks"].append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"  {'OK  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""), flush=True)
        return ok

    print(f"== starting the assistant on port {a.port} ({'fake model' if a.fake_model else 'the installed model'})", flush=True)
    with open(log_f, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(rpa))
        try:
            t0 = time.time()
            ready = False
            while time.time() - t0 < a.load_minutes * 60 and proc.poll() is None:
                st, body = call(a.port, "/ready", timeout=5)
                if st == 200 and body.get("ready"):
                    ready = True
                    break
                time.sleep(2)
            if not check("the model loads", ready, f"{time.time() - t0:.0f} s" if ready else f"see {log_f}"):
                return finish(report, out)
            st, _ = call(a.port, "/health", token=None)
            check("/health answers", st == 200)
            st, _ = call(a.port, "/v1/models", token=None)
            check("model routes refuse a caller without the token", st == 401, f"status {st}")
            st, ver = call(a.port, "/api/assistant/v1/admin/version")
            check("version route", st == 200, json.dumps({k: ver.get(k) for k in ("model_step", "catalog_actions")}))
            for text in REQUESTS[:max(0, a.requests)]:
                t1 = time.time()
                st, r = call(a.port, "/v1/chat/completions",
                             {"model": "ooa-flow-assistant", "messages": [{"role": "user", "content": text}]})
                secs = round(time.time() - t1, 1)
                res = (r.get("ooa") or {}).get("result") or {}
                content = ((r.get("choices") or [{}])[0].get("message") or {}).get("content")
                shape = (st == 200 and res.get("status") in ("flow", "question", "no_flow") and isinstance(content, str)
                         and (res["status"] != "flow" or isinstance(res.get("flow"), dict)))
                report["requests"].append({"request": text, "status": res.get("status"), "seconds": secs,
                                           "attempts": (res.get("verdict") or {}).get("attempts"),
                                           "steps": len((res.get("flow") or {}).get("steps") or [])})
                check(f"chat completion ({res.get('status')}, {secs} s)", shape, text[:60])
            report["ok"] = all(c["ok"] for c in report["checks"])
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
    return finish(report, out)


def finish(report, out):
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\n== integration check {'PASSED' if report['ok'] else 'FAILED'} ({out})", flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
