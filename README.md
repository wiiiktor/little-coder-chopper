# little-coder-chopper

An extension for [little-coder](https://github.com/itayinbarr/little-coder): long tool results reach the model as
the exact sentences the current request needs, and the full text stays one call away.

A small local model's context window fills up fast. One `WebFetch` returns up to 25,000 characters of page text,
and a big file read or a noisy command can return more, while the question usually needs a few sentences of it.
This extension runs the [chopper](https://github.com/wiiiktor/chopper_demo) on such results: a 0.14B encoder
(mmBERT-small, MIT) that reads the request together with the whole text in one pass and keeps only the sentences that
help, word for word. Nothing is rewritten, so every kept sentence is a real quote of the page. It runs as ONNX on
the CPU, so it takes no memory from the model on your GPU.

```
[chopper: kept 1,605 of 25,000 characters (6.4%), the parts that match the current request. If you need more, call ChopperFull with id "c1".]

Barack Hussein Obama II (born August 4, 1961) is an American politician who was the 44th president of the United States …
```

## Install

```bash
git clone https://github.com/wiiiktor/little-coder-chopper ~/.config/little-coder/extensions/chopper
cd ~/.config/little-coder/extensions/chopper
ONNXRUNTIME_NODE_INSTALL_CUDA=skip npm install     # two packages: onnxruntime-node and @huggingface/tokenizers
```

That is all: little-coder loads every extension in that directory on its next launch (`/extensions` lists it).
The first chopped result downloads the model once, about 220 MB, into `~/.cache/little-coder-chopper/`.

## What it does

- **When:** a result of `webfetch`, `read`, `bash` or `BrowserExtract` is longer than 6,000 characters.
- **How much it reads:** the text is cut into pieces of about 1,000 characters; the 12 that share the most words with
  the request go to the chopper (a whole 25,000-character page takes about 18 s on a 16-thread CPU, 12 pieces about 5 s).
- **What the chopper looks for:** your latest request, plus the tool call's own hint when it has one (WebFetch's
  `prompt`, the bash command, the file path).
- **What the model gets:** one line saying how much was kept, then the kept text in its original order. File reads
  and command output are kept in whole lines, so line numbers survive for a later `edit`. If nothing matches, the
  model sees the first 1,500 characters and is told so.
- **Nothing is lost:** the full text is stored, and the `ChopperFull` tool returns it, 8,000 characters at a time,
  whenever the quotes are not enough.
- **`/chopper`** shows how many results were cut and how many characters that saved; `/chopper off` and
  `/chopper on` switch it.

| setting (environment) | default | |
|---|---|---|
| `CHOPPER_TOOLS` | `webfetch,read,bash,BrowserExtract` | tools whose results are chopped |
| `CHOPPER_MIN_CHARS` | `6000` | shorter results are left alone |
| `CHOPPER_VARIANT` | `small` | `base` (0.31B) is slower and a little more accurate |
| `CHOPPER_MAX_PASSAGES` | `12` | read only the 12 pieces of ~1,000 characters that share most words with the request; `0` reads everything (slower) |
| `CHOPPER_THREADS` | onnxruntime's choice | CPU threads for the model |
| `CHOPPER_OFF` | | `1` loads the extension but leaves every result untouched |

## Measured

little-coder on 40 questions of [FRAMES](https://huggingface.co/datasets/google/frames-benchmark) (Google,
Apache-2.0: research questions that need facts from several Wikipedia pages), with its default model Qwen4-35B-A3B
through OpenRouter, given the same 32,768-token window little-coder gives it locally. The same 40 questions without
and with the extension; answers judged by Qwen3-32B against the gold answers:

| | without | with the chopper (default, 12 pieces) | with the chopper reading whole pages |
|---|---|---|---|
| answers right | 32 of 40 | 33 of 40 | 35 of 40 |
| tool-result text the model read, per question | 59,000 characters | 27,000 | 28,000 |
| context compactions (the 32k window full) | 23, in 14 questions | **0** | 5, in 2 questions |
| tool calls per question | 8.6 | 11.8 (1.3 of them ChopperFull) | 11.6 (1.5 ChopperFull) |
| seconds per question | 22 | 61 | 154 |

- **Half the context, no compactions, the same answers.** The 95 chopped results went from 1.94 million characters to
  120,000 (6.2% kept). The accuracy differences are within noise (with the default: 5 questions better, 4 worse).
- **The fallback is used.** The model asked for the full text 53 times in 40 questions; that is why it reads half,
  not 6%, of what it read before.
- **The cost is CPU time.** The extra seconds are the chopper on the CPU; in these runs three agents and another job
  shared one 16-thread CPU, so a single session waits less (about 5 s per long page with the default). The model here
  ran in the cloud: on a local GPU, every one of those 32,000 characters it no longer reads is prefill time saved,
  on every later turn.
- Per-question results and the script are in [`bench/`](bench/).

## Tests

```bash
npm test      # downloads the model on the first run
```

The JavaScript decoding is the one from the chopper's browser demo and gives the same quotes as the Python package
(`chopper-rag`) on the same text.

## License

MIT, like the chopper model and its training code.
