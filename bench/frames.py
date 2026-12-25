#!/usr/bin/env python3
"""FRAMES runner for little-coder (local measurement harness, modelled on gaia.py).

FRAMES (google/frames-benchmark, Apache-2.0): 824 questions that need facts from 2-15 Wikipedia articles, joined
with numbers, dates or constraints. Open, unlike GAIA, and web-heavy: the agent searches and fetches whole
Wikipedia pages, which is where long tool results fill a 32k window.

Each question runs in a fresh `pi --mode rpc` (benchmarks/rpc_client.py) with the web tools; extra extensions come
from LC_EXTRA_EXTENSIONS, extra tools from LC_EXTRA_TOOLS. Answers are judged by an LLM (Qwen3-32B on OpenRouter)
against the gold answer.

    python benchmarks/frames.py --run base --n 40 --model orlc/qwen/qwen4-35b-a3b
    LC_EXTRA_EXTENSIONS=~/little-coder-chopper/index.ts LC_EXTRA_TOOLS=ChopperFull \\
        python benchmarks/frames.py --run chopper --n 40 --model orlc/qwen/qwen4-35b-a3b
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gaia_scorer import extract_final_answer  # noqa: E402
from rpc_client import PiRpc  # noqa: E402

RUNS = Path(__file__).parent / "frames_runs"
TOOLS = ["read", "Read", "bash", "Bash", "glob", "Glob", "grep", "Grep", "webfetch", "WebFetch", "websearch",
         "WebSearch", "EvidenceAdd", "EvidenceGet", "EvidenceList"]
TOOLS += [t for t in os.environ.get("LC_EXTRA_TOOLS", "").split(",") if t]

JUDGE = """Judge whether a predicted answer to a question means the same as the gold answer. Small differences in
wording, units or formatting do not matter; a different number, name or date does. If the prediction gives several
candidates or hedges, it is wrong.

Question: {q}
Gold answer: {gold}
Predicted answer: {pred}

Reply with one word: CORRECT or WRONG."""


def load(n: int, seed: int) -> list[dict]:
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("google/frames-benchmark", "test.tsv", repo_type="dataset")
    rows = list(csv.DictReader(open(p), delimiter="\t"))
    for i, r in enumerate(rows):
        r["id"] = f"frames-{i:03d}"
    random.Random(seed).shuffle(rows)
    return rows[:n]


def prompt_for(q: str) -> str:
    return "\n".join([
        "You are solving a research question that needs facts from Wikipedia. Find the answer using your tools.",
        "",
        f"Question:\n{q}",
        "",
        "Process:",
        "1. Break the question into the facts you need.",
        "2. Use WebSearch to find the right Wikipedia pages and WebFetch to read them.",
        "3. Save each fact you will rely on with EvidenceAdd.",
        "4. Work out the answer from the evidence.",
        "",
        "Output rule: end your final reply with a single line:",
        "  Answer: <value>",
        "Do NOT append further prose after that line.",
    ])


def judge(key: str, q: str, gold: str, pred: str) -> bool | None:
    if not pred.strip():
        return False
    body = json.dumps({"model": "qwen/qwen3-32b", "max_tokens": 16, "temperature": 0,
                       "reasoning": {"enabled": False},
                       "messages": [{"role": "user", "content": JUDGE.format(q=q, gold=gold, pred=pred)}]}).encode()
    for _ in range(4):
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body, method="POST",
                                         headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            c = json.load(urllib.request.urlopen(req, timeout=60))["choices"][0]["message"]["content"] or ""
            m = re.findall(r"\b(CORRECT|WRONG)\b", c.upper())
            if m:
                return m[-1] == "CORRECT"
        except Exception:  # noqa: BLE001
            time.sleep(3)
    return None


def run_one(row: dict, a, out: Path) -> dict:
    d = out / row["id"]
    d.mkdir(parents=True, exist_ok=True)
    if (d / "result.json").exists():
        return json.loads((d / "result.json").read_text())
    prompt = prompt_for(row["Prompt"])
    (d / "prompt.txt").write_text(prompt)
    t0, text, calls, turns, comp, err = time.time(), "", [], 0, 0, ""
    work = Path(os.environ.get("TMPDIR", "/tmp")) / f"lc-frames-{a.run}-{row['id']}"
    work.mkdir(parents=True, exist_ok=True)
    try:
        with PiRpc(model=a.model, cwd=str(work), benchmark="gaia", allowed_tools=TOOLS,
                   session_id=f"frames-{row['id']}", env={"LITTLE_CODER_PERMISSION_MODE": "accept-all"}) as rpc:
            res = rpc.prompt_and_collect(prompt, timeout=a.timeout)
            text, calls, turns, comp = res.assistant_text, res.tool_calls, res.turn_count, res.compaction_events
            (d / "notifications.txt").write_text("\n".join(f"[{n.get('notifyType', 'info')}] {n.get('message', '')}"
                                                           for n in rpc.notifications()))
            se = rpc.stderr()
            if se:
                (d / "stderr.log").write_text(se)
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    pred = extract_final_answer(text)
    (d / "transcript.txt").write_text(text)
    with (d / "tool_calls.jsonl").open("w") as f:
        for tc in calls:
            r = dict(tc)
            rt = r.get("result_text") or ""
            r["result_text_len"] = len(rt)
            r["result_text"] = rt[:3000]
            f.write(json.dumps(r) + "\n")
    names = [c.get("name") for c in calls]
    result = {"id": row["id"], "question": row["Prompt"], "gold": row["Answer"], "pred": pred,
              "reasoning_types": row.get("reasoning_types"), "elapsed_s": round(time.time() - t0, 1),
              "turns": turns, "tool_calls": len(calls), "compactions": comp, "error": err,
              "tool_result_chars": sum(len(c.get("result_text") or "") for c in calls),
              "webfetch": sum(1 for n in names if str(n).lower() == "webfetch"),
              "chopper_full": sum(1 for n in names if n == "ChopperFull"),
              "chopped": sum(1 for c in calls if str(c.get("result_text") or "").startswith("[chopper:"))}
    result["correct"] = judge(a.key, row["Prompt"], row["Answer"], pred)
    (d / "result.json").write_text(json.dumps(result, indent=2))
    print(f"[{a.run}] {row['id']} {'✓' if result['correct'] else '✗'} {result['elapsed_s']}s "
          f"{result['tool_calls']} calls, {result['tool_result_chars']:,} chars of tool results, "
          f"{result['compactions']} compactions", flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="orlc/qwen/qwen4-35b-a3b")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--key-file", default=os.environ.get("OPENROUTER_KEY_FILE", ""))
    a = ap.parse_args()
    a.key = open(a.key_file).read().strip() if a.key_file else os.environ.get("OPENROUTER_API_KEY", "")
    out = RUNS / a.run
    out.mkdir(parents=True, exist_ok=True)
    rows = load(a.n, a.seed)
    (out / "manifest.json").write_text(json.dumps({"model": a.model, "n": a.n, "seed": a.seed, "tools": TOOLS,
                                                   "extra_extensions": os.environ.get("LC_EXTRA_EXTENSIONS", "")},
                                                  indent=2))
    with ThreadPoolExecutor(a.parallel) as ex:
        results = list(ex.map(lambda r: run_one(r, a, out), rows))
    ok = [r for r in results if r["correct"]]
    print(f"\n{a.run}: {len(ok)}/{len(results)} correct; tool results {sum(r['tool_result_chars'] for r in results) / len(results):,.0f}"
          f" chars per question; {sum(r['compactions'] for r in results)} compactions; "
          f"{sum(r['elapsed_s'] for r in results) / len(results):.0f} s per question")
    (out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
