# Measuring the extension on FRAMES

[FRAMES](https://huggingface.co/datasets/google/frames-benchmark) (Google, Apache-2.0) is a set of 824 research
questions whose answers need facts from several Wikipedia pages. It is open, unlike GAIA, and web-heavy: the agent
searches and fetches whole articles, which is exactly where long tool results fill a small window.

`frames.py` runs little-coder's own benchmark client (`benchmarks/rpc_client.py`, one `pi --mode rpc` per question)
with the web tools, and judges each final answer against the gold one with Qwen3-32B on OpenRouter.

```bash
git clone https://github.com/itayinbarr/little-coder && cd little-coder && npm ci
git apply ../little-coder-chopper/bench/harness.patch      # LC_EXTRA_EXTENSIONS and LC_EXTRA_TOOLS for the client
cp ../little-coder-chopper/bench/frames.py benchmarks/
mkdir -p /tmp/piagent && cp ../little-coder-chopper/bench/pi-models.json /tmp/piagent/models.json   # the 32k window
export PI_CODING_AGENT_DIR=/tmp/piagent OPENROUTER_API_KEY=...    # pip install huggingface_hub

python benchmarks/frames.py --run base --n 40 --model openrouter/qwen/qwen4-35b-a3b
LC_EXTRA_EXTENSIONS=$PWD/../little-coder-chopper/index.ts LC_EXTRA_TOOLS=ChopperFull \
    python benchmarks/frames.py --run chopper --n 40 --model openrouter/qwen/qwen4-35b-a3b
```

The model is little-coder's default, Qwen4-35B-A3B, through OpenRouter; `pi-models.json` gives it the 32,768-token
window little-coder registers for it locally, so the agent works under the same pressure as on a laptop. The 40
questions are the first 40 of the file after shuffling with seed 0. `results-*.json` hold our per-question results (without, with the default chopper, with the chopper reading whole pages).

## Chopper CPU time vs the GPU prefill it saves

`prefill/chop_pages.ts` re-fetches the 92 long pages (6,000+ characters) that the run without the extension read with
`webfetch`, using the same extraction, and chops each one exactly as the extension does, timing it on the CPU.
`prefill/prefill.py` then sends each page, full and chopped, to a local llama-server after an 8k-token cached prefix
and records how long the model takes to read it. Measured on one RTX 3090 with a 30B-A3B Q4 model in llama.cpp
(`prefill/result.json`):

| per long page | full page | after chopping |
|---|---|---|
| tokens the model reads | 5,460 | 330 |
| GPU prefill | 4.5 s | 0.45 s |
| chopper on the CPU (16 threads) | – | 5.3 s |
| decode afterwards | 13.7 ms/token | 13.8 ms/token |

Roughly break-even in time: about 4.1 s of prefill saved per page for about 5.3 s on the CPU (which was partly busy
with another job during the timing). The gain is room in the window: no compactions, whose summarization passes and
re-reads are not counted here.

```bash
node bench/prefill/chop_pages.ts <little-coder>/benchmarks/frames_runs/base <pages.jsonl>   # Node >= 22.18
python bench/prefill/prefill.py <pages.jsonl> http://127.0.0.1:8080 bench/prefill/result.json
```
