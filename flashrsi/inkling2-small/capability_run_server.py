#!/usr/bin/env python3
"""Score the capability set against ONE long-lived llama-server load.

usage: capability_run_server.py <gguf> <out.json> [--bin DIR] [--n 4096] [--ctx 8192]
                               [--timeout 5400] [--port 8137] [--only ID[,ID]]

Why this exists. The per-task runner starts a fresh process for every task, so it reloads the
whole model twenty times. A load of this model is about sixteen minutes and a generation is
seconds to minutes, so the loading alone is over five hours and two attempts died inside it --
one when a scratchpad was cleared, one when the session that owned the process ended. Holding
the model in a server and answering twenty prompts against one load brings the set to about
two hours.

The transport changes; the SCORING DOES NOT. The task set, the reply extractor and the regex
checkers are imported from the per-task runner rather than rewritten, and the decode settings
match it: temperature 0, seed 1, the same token budget. The first arithmetic task already has a
scored answer on the old path, so it doubles as a validation of the transport.
"""
import json, os, re, subprocess, sys, time, urllib.request, urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import capability_run as cr   # the checkers, the extractor and the task set live there


def post(port, body, timeout, path="/v1/chat/completions"):
    """Chat completions, NOT raw completion.

    The per-task runner passes a single-turn conversation flag, which runs the model in
    conversation mode and applies the model's own chat template. A raw completion endpoint
    does not, so scoring one path against the other would compare a templated turn with a
    text continuation -- the transport would not be neutral, which is the confound this
    run's validation task was registered to catch. The file declares a chat template, so
    the templated path is the one the model expects.
    """
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait_ready(port, proc, limit):
    """The model load dominates, so this waits in minutes, not seconds."""
    t0 = time.time()
    while time.time() - t0 < limit:
        if proc.poll() is not None:
            return False, f"server exited rc={proc.returncode} during load"
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if json.load(r).get("status") == "ok":
                    return True, f"ready after {time.time()-t0:.0f} s"
        except Exception:
            pass
        time.sleep(10)
    return False, f"not ready within {limit} s"


def main():
    gguf, out = sys.argv[1], sys.argv[2]
    a = sys.argv[3:]
    def opt(name, default, cast=str):
        return cast(a[a.index(name) + 1]) if name in a else default
    bindir = opt("--bin", "/Users/yijun/llama-inkling-wt/build/bin")
    npred  = opt("--n", 4096, int)
    ctx    = opt("--ctx", 8192, int)
    tmo    = opt("--timeout", 5400, int)
    port   = opt("--port", 8137, int)
    only   = [x for x in opt("--only", "").split(",") if x]

    doc = json.load(open(os.path.join(HERE, "capability_set_v1.json")))
    tasks = [t for t in doc["tasks"] if not only or t["id"] in only]

    cmd = [os.path.join(bindir, "llama-server"), "-m", gguf, "-ngl", "0",
           "-c", str(ctx), "--port", str(port), "--host", "127.0.0.1", "--no-warmup"]
    print("launching:", " ".join(cmd), flush=True)
    log = open(out + ".server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)

    ok, why = wait_ready(port, proc, tmo)
    print("load:", why, flush=True)
    if not ok:
        json.dump({"model": gguf, "rows": [], "load_failure": why}, open(out, "w"), indent=1)
        proc.terminate()
        return 1

    rows = []
    for t in tasks:
        t0 = time.time()
        try:
            r = post(port, {"messages": [{"role": "user", "content": t["prompt"]}],
                            "max_tokens": npred, "temperature": 0, "seed": 1,
                            "stream": False}, tmo)
            ch = (r.get("choices") or [{}])[0]
            raw = (ch.get("message") or {}).get("content") or ""
            tg = (r.get("timings") or {}).get("predicted_per_second")
            reply = cr.extract_reply(raw, t["prompt"])
            # A server reply carries no process return code, so the engine-failure screen runs
            # on the text alone; a transport failure raises instead and is caught below.
            why = cr.engine_failed(0, raw, "", reply)
            if why:
                row = {"id": t["id"], "cat": t["cat"], "result": "error", "why": why}
            else:
                row = {"id": t["id"], "cat": t["cat"],
                       "result": "pass" if cr.check(t["check"], reply) else "fail",
                       "reply": reply[:400]}
            row["tps"] = round(tg, 3) if tg else None
            # The file declares an end-of-sequence id but NO end-of-generation set, and the
            # declared id is also the beginning-of-sequence id, so a generation that has
            # finished may still run to the limit. Recording which one ended it is what
            # distinguishes a tokenizer-config artefact from a model that cannot stop.
            row["stop_reason"] = ch.get("finish_reason")
        except urllib.error.URLError as e:
            row = {"id": t["id"], "cat": t["cat"], "result": "error",
                   "why": f"transport: {e}", "tps": None}
        except Exception as e:
            row = {"id": t["id"], "cat": t["cat"], "result": "error",
                   "why": f"{type(e).__name__}: {e}", "tps": None}
        row["secs"] = round(time.time() - t0, 1)
        rows.append(row)
        # Flushed per task and into the repository, because two earlier attempts lost
        # everything they had scored when their only copy did not outlive the run.
        json.dump({"model": gguf, "transport": "llama-server, one load",
                   "ngl": 0, "ctx": ctx, "n_predict": npred, "timeout_s": tmo,
                   "n_tasks": len(doc["tasks"]), "scored": len(rows),
                   "passed": sum(r["result"] == "pass" for r in rows),
                   "failed": sum(r["result"] == "fail" for r in rows),
                   "errors": sum(r["result"] == "error" for r in rows),
                   "rows": rows}, open(out, "w"), indent=1)
        print(f"  {t['id']}: {row['result']} {row['secs']}s tps={row['tps']}", flush=True)

    proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
