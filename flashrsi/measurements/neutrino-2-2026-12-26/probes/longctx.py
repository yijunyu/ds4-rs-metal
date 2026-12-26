import json, sys, time, urllib.request, urllib.error, random
URL = "http://127.0.0.1:8137/v1/chat/completions"
def post(p, timeout=1800):
    r = urllib.request.Request(URL, data=json.dumps(p).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"})
    try:
        return json.loads(urllib.request.urlopen(r, timeout=timeout).read().decode("utf-8","replace"))
    except urllib.error.HTTPError as e:
        return {"_http_error": e.code, "_body": e.read().decode("utf-8","replace")[:800]}
WORDS = ("ledger entry audit quarter vendor invoice reconcile margin freight tariff "
         "depot pallet manifest surcharge rebate accrual variance forecast").split()
def filler(n_lines, seed):
    rnd = random.Random(seed); out = []
    for i in range(n_lines):
        out.append("Line %06d: %s." % (i, " ".join(rnd.choice(WORDS) for _ in range(28))))
    return "\n".join(out)
NEEDLE = ("Line %06d: The Thornquist depot access code for the winter audit is "
          "QX-7741-ZEBRA and it must never be written in the manifest.")
def run(target_lines, depth, label):
    pre = filler(int(target_lines*depth), 11)
    post_ = filler(target_lines - int(target_lines*depth), 97)
    doc = pre + "\n" + (NEEDLE % int(target_lines*depth)) + "\n" + post_
    t0 = time.time()
    r = post({"model": "neutrino-2", "temperature": 0, "seed": 1, "max_tokens": 64, "stream": False,
              "messages": [{"role": "user", "content":
                "Here is an operations log.\n\n" + doc +
                "\n\nWhat is the Thornquist depot access code for the winter audit? Reply with only the code."}]})
    wall = time.time() - t0
    if "_http_error" in r:
        return {"label": label, "ok": False, "http": r["_http_error"], "body": r["_body"], "wall_s": round(wall,1)}
    msg = r["choices"][0]["message"]; txt = (msg.get("content") or "").strip()
    u = r.get("usage", {})
    return {"label": label, "ok": "QX-7741-ZEBRA" in txt, "answer": txt[:120],
            "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "finish_reason": r["choices"][0].get("finish_reason"), "wall_s": round(wall,1),
            "chars": len(doc)}
out = []
for lines, depth, label in [(1250, 0.5, "~63k mid"), (1900, 0.5, "~96k mid"),
                            (2450, 0.5, "~124k mid"), (2450, 0.9, "~124k deep")]:
    res = run(lines, depth, label); out.append(res)
    print(json.dumps(res), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
