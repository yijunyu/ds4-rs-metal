#!/usr/bin/env python3
"""Run the fixed capability set against one GGUF and score it mechanically.

usage: capability_run.py <gguf> <out.json> [--bin PATH] [--n 320]

Discipline this file is built to:

  * The task set and every checker were fixed and verified BEFORE any model ran
    (capability_set_v1.json, sha256 recorded in spec.json). This runner does not
    choose or alter them.
  * A skip is not a pass. A task whose generation fails is scored `error`, never 0
    silently and never 1; the summary reports passes, failures AND errors apart.
  * Model-emitted code is UNTRUSTED: python3 -I, fresh temp dir, minimal env,
    hard timeout. That is a bound, not a sandbox, and the set says so.
  * UNVERIFIED, and marked so in the output: the extraction of the assistant's
    reply from llama-cli's stdout. The exact transcript shape has not been seen
    yet -- the chip was held by another workload when this was written -- so
    `extraction_verified` is false in the output until a real transcript is read
    and this comment is replaced by what was observed.
"""
import json, re, subprocess, sys, tempfile, os, hashlib, time

SET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "capability_set_v1.json")

def extract_reply(stdout: str, prompt: str) -> str:
    """Best effort, and declared unverified. Drop everything up to the prompt's
    last occurrence, then strip common chat-template markers."""
    s = stdout
    i = s.rfind(prompt.strip()[:60])
    if i >= 0:
        s = s[i + len(prompt.strip()[:60]):]
    s = re.sub(r"<\|[^|>]*\|>", "", s)
    s = re.sub(r"^\s*(assistant|model)\s*[:\n]", "", s, flags=re.I)
    return s.strip()

def check(c, text):
    if c["kind"] == "regex":
        return bool(re.search(c["pat"], text))
    if c["kind"] == "json":
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return False
        try:
            return json.loads(m.group(0)) == c["want"]
        except Exception:
            return False
    if c["kind"] == "python":
        m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
        code = m.group(1) if m else text
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "cand.py")
            open(src, "w").write(code + f"\n\nprint({c['call']})\n")
            try:
                r = subprocess.run(["python3", "-I", src], capture_output=True,
                                   text=True, timeout=8, cwd=td,
                                   env={"PATH": "/usr/bin:/bin"})
            except subprocess.TimeoutExpired:
                return False
            return r.stdout.strip() == str(c["want"])
    raise ValueError(f"unknown check kind {c['kind']}")

def main():
    gguf, out = sys.argv[1], sys.argv[2]
    binp = "/Users/yijun/llama-inkling-wt/build/bin/llama-cli"
    npred = 320
    a = sys.argv[3:]
    if "--bin" in a: binp = a[a.index("--bin") + 1]
    if "--n" in a:   npred = int(a[a.index("--n") + 1])
    for p in (gguf, binp, SET):
        if not os.path.exists(p):
            print(f"MISSING {p}", file=sys.stderr); sys.exit(65)

    raw = open(SET, "rb").read()
    doc = json.loads(raw)
    rows, npass, nerr = [], 0, 0
    for t in doc["tasks"]:
        t0 = time.time()
        try:
            r = subprocess.run([binp, "-m", gguf, "-st", "-p", t["prompt"],
                                "--temp", "0", "-s", "1", "-n", str(npred),
                                "--no-warmup"],
                               capture_output=True, text=True, timeout=900)
            reply = extract_reply(r.stdout, t["prompt"])
            if not reply:
                rows.append({"id": t["id"], "cat": t["cat"], "result": "error",
                             "why": "empty reply after extraction",
                             "stdout_len": len(r.stdout)})
                nerr += 1
                continue
            ok = check(t["check"], reply)
            npass += int(ok)
            rows.append({"id": t["id"], "cat": t["cat"],
                         "result": "pass" if ok else "fail",
                         "reply": reply[:400], "secs": round(time.time() - t0, 1)})
        except subprocess.TimeoutExpired:
            rows.append({"id": t["id"], "cat": t["cat"], "result": "error",
                         "why": "generation timeout 900 s"})
            nerr += 1

    n = len(doc["tasks"])
    summary = {
        "model": gguf,
        "set_sha256": hashlib.sha256(raw).hexdigest(),
        "n_tasks": n, "passed": npass, "failed": n - npass - nerr, "errors": nerr,
        "score": round(npass / n, 4),
        "score_note": "errors count as NOT passed but are reported separately: a run with errors is not comparable to a clean one",
        "extraction_verified": False,
        "extraction_note": "the assistant-reply extraction from llama-cli stdout has not been checked against a real transcript; until it is, a low score may be the extractor's fault rather than the model's",
        "per_category": {c: {"pass": sum(1 for r in rows if r["cat"] == c and r["result"] == "pass"),
                             "n": sum(1 for r in rows if r["cat"] == c)}
                         for c in sorted({t["cat"] for t in doc["tasks"]})},
        "rows": rows,
    }
    json.dump(summary, open(out, "w"), indent=1)
    print(f"{summary['score']:.4f} passed={npass}/{n} errors={nerr} extraction_verified=False")

if __name__ == "__main__":
    main()
