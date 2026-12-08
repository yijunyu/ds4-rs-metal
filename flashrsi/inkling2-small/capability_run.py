#!/usr/bin/env python3
"""Run the fixed capability set against one GGUF and score it mechanically.

usage: capability_run.py <gguf> <out.json> [--bin PATH] [--n 320] [--ngl 0] [--timeout 5400]

Discipline this file is built to:

  * The task set and every checker were fixed and verified BEFORE any model ran
    (capability_set_v1.json, sha256 recorded in spec.json). This runner does not
    choose or alter them.
  * A skip is not a pass. A task whose generation fails is scored `error`, never 0
    silently and never 1; the summary reports passes, failures AND errors apart.
  * Model-emitted code is UNTRUSTED: python3 -I, fresh temp dir, minimal env,
    hard timeout. That is a bound, not a sandbox, and the set says so.
  * The token budget is 4096, and its JUSTIFICATION WAS RETRACTED in round 9.
    Round 6 reasoned: fp1 exhausted 1536 tokens on AD-IQ2_M, so give it 4096.
    Round 9 doubled it again to 8192 inside a 16384 context and kept the tail of
    the thought: fp1 on that file was LOOPING, repeating two sentences about the
    1951 Nobel Prize verbatim through 28193 characters. A loop has no appetite to
    measure, so the 1536 figure never justified 4096 or anything else. 4096 now
    stands on a different footing: it is enough for every task on both arms that
    terminates at all (the other nineteen finish well inside it, the slowest in
    about 106 s), and a task that exhausts it is reported as a LOOP or as a budget
    error, which are different rows calling for different actions.
  * (fixed 2026-12-07) The summary line printed a hardcoded
    `extraction_verified=False` while the JSON it described said True. A reported
    value must come from the thing it describes; it now reads the summary.
  * VERIFIED against a real transcript: the extraction of the assistant's
    reply from llama-cli's stdout. The exact transcript shape has not been seen
    yet -- the chip was held by another workload when this was written -- so
    `extraction_verified` is false in the output until a real transcript is read
    and this comment is replaced by what was observed.
"""
import json, re, subprocess, sys, tempfile, os, hashlib, time, zlib

SET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "capability_set_v1.json")

def extract_reply(stdout: str, prompt: str) -> str:
    """VERIFIED against a real llama-cli transcript on 2026-12-07 (Inkling-2-Mini
    Uncensored AD-IQ2_M at /Volumes/Data/inkling2, 8,665,091,680 bytes, -st, temp 0). The observed shape is:

        > <prompt>
        [Start thinking]
        ...chain of thought...
        [End thinking]

        30492

        [ Prompt: 32.9 t/s | Generation: 13.6 t/s ]
        Exiting...

    So: everything after the '> <prompt>' echo, with the thinking block, the
    timings line and the exit notice removed. Inkling-2 is a THINKING model and
    spent ~160 tokens reasoning about 847*36, which is why n_predict has to be
    generous: at -n 48 the run was cut off mid-thought and would have scored a
    correct model as wrong.

    PROVENANCE, settled 2026-12-07 in round 7. Round 6's commit message claimed this
    comment had been corrected from IQ2_M to UD-IQ2_XXS, on the claim that UD-IQ2_XXS was
    the only Mini GGUF on this host. Two things were wrong. The edit never landed -- the
    replacement pattern omitted the line break and str.replace silently matched nothing,
    with no assertion to catch it -- and the claim behind it was false, because the search
    covered /Volumes/Data/models and ~/models but not /Volumes/Data/inkling2, which holds
    the AD-IQ2_M file above and two larger Uncensored quants. So the original attribution
    was right all along: this transcript is the AD-IQ2_M model's. UD-IQ2_XXS, measured
    solo in round 7 with 58 GB of free pages, cannot generate a single token here --
    kIOGPUCommandBufferCallbackErrorOutOfMemory on the first command buffer."""
    s = stdout.replace("\r", "")
    m = re.search(r"^> .*$", s, flags=re.M)
    if m:
        s = s[m.end():]
    s = re.sub(r"\[Start thinking\].*?\[End thinking\]", "", s, flags=re.S)
    s = re.sub(r"\[Start thinking\].*\Z", "", s, flags=re.S)   # truncated: no answer
    s = re.sub(r"^\s*\[ Prompt:.*$", "", s, flags=re.M)
    s = re.sub(r"^\s*Exiting\.\.\..*$", "", s, flags=re.M)
    s = re.sub(r"<\|[^|>]*\|>", "", s)
    return s.strip()


def decode_tps(stdout: str):
    """llama-cli prints '[ Prompt: X t/s | Generation: Y t/s ]'. Y is the decode
    rate for THIS run; returned so a capability run also yields a speed reading
    rather than needing a separate one."""
    m = re.search(r"Generation:\s*([0-9.]+)\s*t/s", stdout)
    return float(m.group(1)) if m else None


ENGINE_FAILURE = (
    # (added 2026-12-07, round 6) Signatures of the ENGINE failing, read off a real
    # transcript: every one of the twenty tasks in the UD-IQ2_XXS arm came back as
    # "Error: Compute error." and the runner scored all twenty as `fail`, i.e. as wrong
    # answers, producing a 0/20 that would read as total incapacity. The return code was
    # never checked. A generation that did not happen is an `error`; only a generation
    # that happened and missed is a `fail`. This is the same rule as "a skip is not a
    # pass", in the direction that had been left open.
    "Error: Compute error.",
    "compute error",
    "kIOGPUCommandBufferCallbackError",
    "ggml_metal_graph_compute",
    "failed to allocate",
    "unable to load model",
    "error while handling",
)


def repetition(text, threshold=0.40, min_chars=300):
    """Is this text repeating itself? Returns a verdict with the number behind it.

    (added 2026-12-07, round 9) fp1 on AD-IQ2_M overran a 4096-token budget, then an 8192
    one, and the tail showed the SAME two sentences about the 1951 Nobel Prize repeating
    verbatim. The row said 'a budget shortfall, NOT a wrong answer', which is true about the
    mechanism and misleading about the cause: raising the budget cannot end a loop, and the
    4096 budget itself had been justified by reading an earlier instance of this same loop as
    an appetite. A budget error and a loop call for different actions, so they need different
    names.

    The test is a zlib ratio, and the threshold was MEASURED rather than chosen (2026-12-07,
    800-character samples): the real fp1 loop tail 0.242, a stub looping one numbered sentence
    0.128, random words 0.627, the real ar1 thinking 0.78, ordinary prose 0.59. 0.40 sits
    between the two groups with wide margin on both sides. A first attempt counted repeated
    60-character shingles and MISSED the numbered stub entirely, because every line differed
    by its number -- which is why this one carries its measurement.

    Short text is not judged at all: a ratio on 182 characters means little, so anything under
    min_chars returns None rather than a verdict."""
    t = " ".join((text or "").split())
    if len(t) < min_chars:
        return None
    b = t.encode()
    r = len(zlib.compress(b, 9)) / len(b)
    if r > threshold:
        return None
    return {"zlib_ratio": round(r, 3), "threshold": threshold, "chars": len(b),
            "basis": "measured 2026-12-07: loops 0.13-0.24, non-loops 0.59-0.78"}


def engine_failed(returncode, stdout, stderr, reply):
    """Return the reason this generation did not happen, or None if it did."""
    if returncode != 0:
        return f"llama-cli exited {returncode}"
    hay = (stdout or "") + "\n" + (stderr or "")
    for sig in ENGINE_FAILURE:
        if sig.lower() in reply.lower() or sig.lower() in hay.lower():
            return f"engine failure signature in transcript: {sig!r}"
    return None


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

HOST = {}
CTX = {}


def host_fingerprint():
    """What the machine looked like when the run STARTED. Recorded in the result file
    because round 6's twenty compute errors left contention as a candidate cause that
    could not be checked afterwards: the earlier 19-of-20 run's artifact was lost and
    nobody had written down how much memory was free or who else was resident. A result
    that cannot be compared against the state it was taken in cannot settle that
    question, and the state costs three cheap reads to capture."""
    def sh(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception as e:
            return f"unavailable: {e}"
    free_pages = sh("vm_stat | awk '/Pages free/ {print $3}' | tr -d '.'")
    try:
        free_mb = round(int(free_pages) * 16384 / 1048576, 1)
    except Exception:
        free_mb = None
    return {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pages_free": free_pages,
        "free_mb": free_mb,
        "swap": sh("sysctl -n vm.swapusage"),
        "large_resident_procs": sh(
            "ps -Ao rss,comm | sort -rn | awk 'NR<=6 && $1>1000000 "
            "{printf \"%s=%.1fGB \", $2, $1/1048576}'"),
        "note": "captured at run start, not per task; a co-tenant can appear or leave mid-run",
    }


def summarise(doc, rows, gguf, raw):
    """Build the summary from the rows scored SO FAR, so it can be written after
    every task. `failed` counts only scored rows; `scored` says how many of the n
    tasks the file covers, so a partial file can never be read as a complete run."""
    npass = sum(1 for r in rows if r["result"] == "pass")
    nerr  = sum(1 for r in rows if r["result"] == "error")
    n = len(doc["tasks"])
    summary = {
        "model": gguf,
        "set_sha256": hashlib.sha256(raw).hexdigest(),
        "n_tasks": n, "passed": npass, "failed": len(rows) - npass - nerr, "errors": nerr,
        "score": round(npass / n, 4),
        "scored": len(rows),
        "score_note": "errors count as NOT passed but are reported separately: a run with errors is not comparable to a clean one",
        "host_at_start": HOST,
        "ctx": CTX.get("n"),
        "ctx_note": "the -c passed to llama-cli; null means the engine default. Round 7: the"
                    " default OOMs the first Metal command buffer on UD-IQ2_XXS while 58 GB"
                    " of host pages are free, and both Mini files declare a 1048576-token"
                    " context. Two results taken at different ctx are not the same"
                    " measurement.",
        "extraction_verified": True,
        "extraction_note": "verified 2026-12-07 against a real Inkling-2-Mini transcript: the > prompt echo, the [Start thinking]..[End thinking] block, the timings line and the exit notice are all removed. A reply whose thinking block is UNTERMINATED means n_predict ran out and the task is scored error, not fail.",
        "per_category": {c: {"pass": sum(1 for r in rows if r["cat"] == c and r["result"] == "pass"),
                             "n": sum(1 for r in rows if r["cat"] == c)}
                         for c in sorted({t["cat"] for t in doc["tasks"]})},
        "rows": rows,
    }
    return summary


def main():
    gguf, out = sys.argv[1], sys.argv[2]
    binp = "/Users/yijun/llama-inkling-wt/build/bin/llama-cli"
    npred = 4096
    a = sys.argv[3:]
    if "--bin" in a: binp = a[a.index("--bin") + 1]
    if "--n" in a:   npred = int(a[a.index("--n") + 1])
    resume = "--resume" in a
    # --ngl N (default 0): see the comment at the invocation. Zero is the only value measured
    # to generate on a host whose memory is smaller than the weights.
    ngl = 0
    if "--ngl" in a: ngl = int(a[a.index("--ngl") + 1])
    # --timeout S (default 5400): the old fixed 900 was shorter than the token budget takes at
    # the measured rate, so a working run would have been cut off and recorded as an error.
    task_timeout = 5400
    if "--timeout" in a: task_timeout = int(a[a.index("--timeout") + 1])
    # (added 2026-12-07, round 7) --only ID[,ID]: run a SUBSET. Selection only; it does
    # not touch the set, the checkers or the budget, and the summary still reports n_tasks
    # as 20 with `scored` saying how many were run, so a subset can never be read as a
    # full result. It exists so a cheap one-task probe can decide whether a twenty-task
    # run is worth the device time, after round 6 spent a whole window on twenty engine
    # failures.
    only = None
    if "--only" in a:
        only = [x for x in a[a.index("--only") + 1].split(",") if x]
    # (added 2026-12-07, round 7) --ctx N: pass -c N to llama-cli. Round 7 measured why the
    # UD-IQ2_XXS arm returned "Error: Compute error." for every task: with no -c, the engine
    # died on its FIRST Metal command buffer with
    # kIOGPUCommandBufferCallbackErrorOutOfMemory while 58 GB of host pages were free, and
    # the same file with -c 2048 answered 847*36 correctly at 8.8 tok/s. Both Mini files
    # declare inkling2_loop.context_length = 1048576, so the default context is the thing
    # that does not fit, not the weights.
    #
    # It MUST be larger than the token budget or the budget cannot be spent: n_predict 4096
    # inside a 2048-token context would truncate the very thinking the budget exists for,
    # and a truncated thought is scored `error` by the unterminated-block rule -- a budget
    # shortfall wearing the mask of a context shortfall. Checked here rather than left to
    # the caller.
    ctx = None
    if "--ctx" in a:
        ctx = int(a[a.index("--ctx") + 1])
        if ctx < npred + 512:
            print(f"--ctx {ctx} is not larger than the {npred}-token budget plus the prompt; "
                  f"a run like that scores a context shortfall as a budget error",
                  file=sys.stderr)
            sys.exit(69)
    for p in (gguf, binp, SET):
        if not os.path.exists(p):
            print(f"MISSING {p}", file=sys.stderr); sys.exit(65)

    # (added 2026-12-07, round 6) One output file, one writer. Two sessions drove this
    # campaign at the same time, both ran THIS script from this working directory with
    # DIFFERENT models, and both wrote flashrsi/inkling2-small/runs/mini_cap_r6.json.
    # Each process rewrites the whole file from its own rows, so the file alternated
    # between two arms: the UD-IQ2_XXS arm's completed 20-row result was overwritten by
    # the AD-IQ2_M arm's 2-row snapshot within a minute of being read, and the launcher
    # log was truncated the same way. The numbers were never mixed inside one flush, but
    # the artifact behind a recorded claim did not survive. A lock is mechanical where a
    # convention is not.
    lock = out + ".lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        held = open(lock).read().strip()
        pid = held.split()[0] if held else ""
        alive = False
        if pid.isdigit():
            try:
                os.kill(int(pid), 0)       # signal 0: existence test, delivers nothing
                alive = True
            except ProcessLookupError:
                alive = False
            except PermissionError:
                alive = True               # exists, owned by someone else
        if alive:
            print(f"REFUSED: {out} is being written by: {held}\n"
                  f"Use a different output path -- one file, one writer.", file=sys.stderr)
            sys.exit(67)
        print(f"stale lock from {held}; taking it over", file=sys.stderr)
        fd = os.open(lock, os.O_CREAT | os.O_TRUNC | os.O_WRONLY)
    os.write(fd, f"{os.getpid()} {gguf} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n".encode())
    os.close(fd)
    import atexit
    atexit.register(lambda: os.path.exists(lock) and os.unlink(lock))

    if only is not None:
        known = {t["id"] for t in json.load(open(SET))["tasks"]}
        unknown = [i for i in only if i not in known]
        if unknown:
            print(f"--only names no such task: {unknown}; a run that scores nothing is not "
                  f"a result", file=sys.stderr)
            sys.exit(68)

    CTX["n"] = ctx
    HOST.update(host_fingerprint())
    print(f"host at start: {HOST['free_mb']} MB free, {HOST['swap']}, "
          f"resident: {HOST['large_resident_procs'] or 'none over 1 GB'}", file=sys.stderr)

    raw = open(SET, "rb").read()
    doc = json.loads(raw)
    rows, npass, nerr = [], 0, 0

    # (added 2026-12-07, round 6) Checkpoint after EVERY task, and allow --resume.
    # Twenty tasks at up to a 900 s timeout each can outlast a lease window, and
    # writing out.json only at the end means a kill at the lease boundary destroys
    # every transcript already paid for -- which is how this campaign's raw round
    # 1-5 transcripts were lost. Nothing about WHAT is scored changes: same set, same
    # checkers, same budget; --resume only declines to re-run a task already scored
    # in <out>.
    done = {}
    if resume and os.path.exists(out):
        try:
            for r in json.load(open(out)).get("rows", []):
                done[r["id"]] = r
        except Exception as e:
            print(f"resume: cannot read {out}: {e}", file=sys.stderr); sys.exit(66)
        print(f"resume: {len(done)} task(s) already scored, re-running none of them",
              file=sys.stderr)

    def flush():
        json.dump(summarise(doc, rows, gguf, raw), open(out, "w"), indent=1)

    for t in doc["tasks"]:
        if only is not None and t["id"] not in only:
            continue
        if t["id"] in done:
            r = done[t["id"]]
            rows.append(r)
            npass += int(r["result"] == "pass")
            nerr  += int(r["result"] == "error")
            print(f"  {t['id']}: {r['result']} (from {out}, not re-run)", file=sys.stderr)
            continue
        t0 = time.time()
        try:
            # -ngl: how many layers go to the GPU. Round 7 passed none, so a Metal build
            # defaulted to offloading every layer and died on the first command buffer with
            # an out-of-memory callback -- the weights do not fit in the GPU's working set.
            # Zero keeps them out of GPU memory and leaves the mapped file to the page
            # cache, whose pages are evictable, which is how a model larger than memory runs
            # slowly rather than not at all. Measured 2026-12-08: 0.2 tok/s generating, with
            # the wired figure flat and no swap growth.
            cmd = [binp, "-m", gguf, "-st", "-p", t["prompt"],
                   "--temp", "0", "-s", "1", "-n", str(npred), "--no-warmup",
                   "-ngl", str(ngl)]
            if ctx is not None:
                cmd += ["-c", str(ctx)]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=task_timeout)
            reply = extract_reply(r.stdout, t["prompt"])
            why = engine_failed(r.returncode, r.stdout, r.stderr, reply)
            if why:
                rows.append({"id": t["id"], "cat": t["cat"], "result": "error",
                             "why": why,
                             "reply": reply[:400],
                             "stderr_tail": (r.stderr or "")[-400:],
                             "secs": round(time.time() - t0, 1),
                             "tps": decode_tps(r.stdout)})
                nerr += 1
                print(f"  {t['id']}: error ({why})", file=sys.stderr)
                flush()
                continue
            if "[Start thinking]" in r.stdout and "[End thinking]" not in r.stdout:
                # (added 2026-12-07, round 8) Keep the TAIL of the unterminated thought.
                # Round 8b hit this on fp1 at ctx 8192, where there was room for four times
                # the budget, so the budget really is the limit for that task on that model --
                # but the row carried no thinking at all (the extractor strips the block, so
                # the reply was empty), and looping cannot be told from reasoning without it.
                # The appetite cannot be measured from a row that threw the evidence away.
                think = re.search(r"\[Start thinking\](.*)\Z", r.stdout, flags=re.S)
                tail = (think.group(1)[-800:] if think else "")
                rep = repetition(tail)
                why = (f"n_predict {npred} ran out mid-thought while the thought was REPEATING "
                       f"itself (zlib ratio {rep['zlib_ratio']} on {rep['chars']} chars, "
                       f"threshold {rep['threshold']}): a LOOP, not an appetite -- a larger "
                       f"budget will not end it"
                       if rep else
                       f"n_predict {npred} ran out mid-thought; a budget shortfall, NOT a wrong answer")
                rows.append({"id": t["id"], "cat": t["cat"], "result": "error",
                             "why": why,
                             "loop_suspected": bool(rep),
                             "repetition": rep,
                             "thinking_tail": tail,
                             "thinking_chars": len(think.group(1)) if think else 0,
                             "secs": round(time.time() - t0, 1),
                             "tps": decode_tps(r.stdout)})
                nerr += 1
                flush()
                continue
            if not reply:
                rows.append({"id": t["id"], "cat": t["cat"], "result": "error",
                             "why": "empty reply after extraction",
                             "stdout_len": len(r.stdout)})
                nerr += 1
                flush()
                continue
            ok = check(t["check"], reply)
            npass += int(ok)
            rows.append({"id": t["id"], "cat": t["cat"],
                         "result": "pass" if ok else "fail",
                         "reply": reply[:400], "secs": round(time.time() - t0, 1),
                         "tps": decode_tps(r.stdout)})
            print(f"  {t['id']}: {rows[-1]['result']} {rows[-1]['secs']}s", file=sys.stderr)
            flush()
        except subprocess.TimeoutExpired:
            rows.append({"id": t["id"], "cat": t["cat"], "result": "error",
                         "why": f"generation timeout {task_timeout} s"})
            nerr += 1
            flush()

    summary = summarise(doc, rows, gguf, raw)
    json.dump(summary, open(out, "w"), indent=1)
    n = len(doc["tasks"])
    print(f"{summary['score']:.4f} passed={summary['passed']}/{n} errors={summary['errors']} scored={summary['scored']}/{n} extraction_verified={summary['extraction_verified']}")


if __name__ == "__main__":
    main()
