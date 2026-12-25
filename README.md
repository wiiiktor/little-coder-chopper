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
| `CHOPPER_THREADS` | onnxruntime's choice | CPU threads for the model |
| `CHOPPER_OFF` | | `1` loads the extension but leaves every result untouched |

## Measured

MEASUREMENTS

## Tests

```bash
npm test      # downloads the model on the first run
```

The JavaScript decoding is the one from the chopper's browser demo and gives the same quotes as the Python package
(`chopper-rag`) on the same text.

## License

MIT, like the chopper model and its training code.
