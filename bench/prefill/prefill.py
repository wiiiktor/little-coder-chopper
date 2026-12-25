"""GPU prefill time that the chopper saves, measured on a local llama-server (one RTX 3090).
For each re-fetched page: an agent-like prefix (~8k tokens, cached once) + the tool result, either the full page or the
kept sentences; the server reports how long it took to read the new tokens (prompt_ms) and to write 64 tokens.
usage: python prefill.py <pages.jsonl> <server url> <out.json>"""
import json, sys, statistics as st, urllib.request
pages, url, out = sys.argv[1], sys.argv[2], sys.argv[3]
R = [json.loads(l) for l in open(pages)]
def post(path, body):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())
prefix = "You are a coding and research agent. Earlier tool results follow.\n\n" + "\n\n".join(r["full"][:3000] for r in R[:11])
def run(text):
    body = {"prompt": prefix + "\n\nTool result:\n" + text + "\n\nAnswer:", "n_predict": 64, "temperature": 0, "cache_prompt": True,
            "id_slot": 0, "ignore_eos": True}
    t = post("/completion", body)["timings"]
    return t["prompt_n"], t["prompt_ms"], t["predicted_n"], t["predicted_ms"]
run("warm-up"); run("warm-up again")                  # caches the prefix in slot 0
rows = []
for r in R:
    fn, fms, fpn, fpms = run(r["full"]); kn, kms, kpn, kpms = run(r["kept"])
    rows.append({"url": r["url"], "chop_ms": r["chop_ms"], "full_tok": fn, "full_prefill_ms": fms, "kept_tok": kn, "kept_prefill_ms": kms,
                 "full_decode_ms_per_tok": fpms / fpn, "kept_decode_ms_per_tok": kpms / kpn})
    print(f"{fn:6d} tok {fms:7.0f} ms | {kn:5d} tok {kms:6.0f} ms | chop {r['chop_ms']} ms", flush=True)
s = lambda k: st.mean(x[k] for x in rows)
summ = {"pages": len(rows), "full_tok": s("full_tok"), "kept_tok": s("kept_tok"), "full_prefill_ms": s("full_prefill_ms"),
        "kept_prefill_ms": s("kept_prefill_ms"), "saved_prefill_ms": s("full_prefill_ms") - s("kept_prefill_ms"), "chop_ms": s("chop_ms"),
        "full_decode_ms_per_tok": s("full_decode_ms_per_tok"), "kept_decode_ms_per_tok": s("kept_decode_ms_per_tok")}
json.dump({"summary": summ, "rows": rows}, open(out, "w"), indent=1); print(json.dumps(summ, indent=1))
