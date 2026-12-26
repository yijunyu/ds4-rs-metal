import json, time, urllib.request
URL="http://127.0.0.1:8137/v1/chat/completions"
def one(n):
    p={"model":"neutrino-2","temperature":0,"seed":1,"max_tokens":n,"stream":False,
       "messages":[{"role":"user","content":"Write a detailed numbered checklist for commissioning a cold-storage depot. Be thorough."}]}
    t0=time.time(); r=json.loads(urllib.request.urlopen(urllib.request.Request(URL,data=json.dumps(p).encode(),
        headers={"Content-Type":"application/json","Authorization":"Bearer local"}),timeout=900).read().decode())
    w=time.time()-t0; u=r.get("usage",{})
    return {"max_tokens":n,"completion_tokens":u.get("completion_tokens"),"prompt_tokens":u.get("prompt_tokens"),
            "wall_s":round(w,2),"finish":r["choices"][0].get("finish_reason")}
a=one(64); b=one(512)
slope=(b["completion_tokens"]-a["completion_tokens"])/(b["wall_s"]-a["wall_s"])
out={"short_64":a,"short_512":b,"decode_tps_slope":round(slope,2),
     "naive_512_tps":round(b["completion_tokens"]/b["wall_s"],2)}
print(json.dumps(out,indent=1))
json.dump(out,open("/private/tmp/claude-502/s/704710454313/scratchpad/nv2env/decode131.json","w"),indent=1)
