#!/usr/bin/env python3
"""Score capability_set_v1.json against a RUNNING fermion serve endpoint.

Transport only. The task set, the reply extractor, the engine-failure screen and the regex
checkers are imported from capability_run.py unchanged, exactly as capability_run_server.py
does for llama-server, so the Neutrino-2 score is comparable with Inkling-2-Mini's 19/20.
Decode settings match that path: temperature 0, seed 1.
"""
import json, os, sys, time, urllib.request, urllib.error

SET = "/Users/yijun/ds4-rs-metal/flashrsi/inkling2-small"
sys.path.insert(0, SET)
import capability_run as cr

port, out = int(sys.argv[1]), sys.argv[2]
npred = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
doc = json.load(open(os.path.join(SET, "capability_set_v1.json")))

def post(body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

rows = []
for t in doc["tasks"]:
    t0 = time.time()
    try:
        r = post({"messages": [{"role": "user", "content": t["prompt"]}],
                  "max_tokens": npred, "temperature": 0, "seed": 1, "stream": False})
        ch = (r.get("choices") or [{}])[0]
        raw = (ch.get("message") or {}).get("content") or ""
        reply = cr.extract_reply(raw, t["prompt"])
        why = cr.engine_failed(0, raw, "", reply)
        if why:
            row = {"id": t["id"], "cat": t["cat"], "result": "error", "why": why}
        else:
            row = {"id": t["id"], "cat": t["cat"],
                   "result": "pass" if cr.check(t["check"], reply) else "fail",
                   "reply": reply[:400]}
        u = r.get("usage") or {}
        row["completion_tokens"] = u.get("completion_tokens")
        row["prompt_tokens"] = u.get("prompt_tokens")
        row["stop_reason"] = ch.get("finish_reason")
    except Exception as e:
        row = {"id": t["id"], "cat": t["cat"], "result": "error", "why": f"{type(e).__name__}: {e}"}
    row["secs"] = round(time.time() - t0, 2)
    ct = row.get("completion_tokens")
    row["tps"] = round(ct / row["secs"], 2) if ct and row["secs"] > 0 else None
    rows.append(row)
    json.dump({"model": "FermionResearch/Neutrino-2", "transport": "fermion serve, one load",
               "n_predict": npred, "n_tasks": len(doc["tasks"]), "scored": len(rows),
               "passed": sum(x["result"] == "pass" for x in rows),
               "failed": sum(x["result"] == "fail" for x in rows),
               "errors": sum(x["result"] == "error" for x in rows),
               "rows": rows}, open(out, "w"), indent=1)
    print(f"  {t['id']}: {row['result']} {row['secs']}s tok={ct} tps={row['tps']}", flush=True)
print("passed", sum(x["result"] == "pass" for x in rows), "of", len(rows))
