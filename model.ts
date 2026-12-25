// Loads the chopper: its ONNX graph (mmBERT encoder + KEEP head + ANSWER/SEARCH head) on onnxruntime-node, on the CPU,
// and its tokenizer through @huggingface/tokenizers. Files come from Hugging Face once and are kept in
// ~/.cache/little-coder-chopper/<variant>/ (CHOPPER_CACHE to move it).
import { existsSync, mkdirSync, readFileSync, renameSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { Tokenizer } from "@huggingface/tokenizers";
import * as ort from "onnxruntime-node";
// @ts-ignore - plain ES module
import { Chopper, splitPassages } from "./chopper.js";

// a fixed revision: the files the published chopper results were measured with
const REVISION = "a4bf00014d3f5da4342e69281ed0adc2ec47feb5";
const ROOT = `https://huggingface.co/wiiiktor/chopper_mmbert/resolve/${REVISION}/onnx/`;
const DIRS: Record<string, string> = { small: "mmbert-small/", base: "mmbert-base/" };
const FILES = ["model.onnx", "tokenizer.json", "tokenizer_config.json", "chopper_config.json"];

/** The tokenizer API chopper.js was written against (transformers.js), on top of the lighter tokenizers package. */
class TokenizerAdapter {
  t: Tokenizer;
  vocab: Record<string, number>;
  sep_token: string;
  sep_token_id: number;
  eos_token_id: number;
  all_special_tokens: string[];

  constructor(json: any, config: any) {
    this.t = new Tokenizer(json, config);
    this.vocab = { ...(json.model?.vocab ?? {}) };
    for (const a of json.added_tokens ?? []) this.vocab[a.content] = a.id;
    const tok = (k: string) => (typeof config[k] === "string" ? config[k] : config[k]?.content);
    this.sep_token = tok("sep_token") ?? "<eos>";
    this.sep_token_id = this.vocab[this.sep_token];
    this.eos_token_id = this.vocab[tok("eos_token") ?? "<eos>"];
    this.all_special_tokens = (json.added_tokens ?? []).filter((a: any) => a.special).map((a: any) => a.content);
  }

  encode(text: string, opts: { add_special_tokens?: boolean } = {}): number[] {
    return Array.from(this.t.encode(text, { add_special_tokens: opts.add_special_tokens ?? false }).ids as number[]);
  }

  get_vocab(): Record<string, number> {
    return this.vocab;
  }
}

async function fetchTo(url: string, path: string): Promise<void> {
  const r = await fetch(url, { redirect: "follow" });
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const tmp = path + ".part";
  writeFileSync(tmp, new Uint8Array(await r.arrayBuffer()));
  renameSync(tmp, path);
}

export function cacheDir(variant: string): string {
  return join(process.env.CHOPPER_CACHE || join(homedir(), ".cache", "little-coder-chopper"), variant);
}

/** Download what is missing (about 220 MB for "small", 450 MB for "base"), then load. */
export async function loadChopper(variant = "small", threads = 0): Promise<any> {
  if (!DIRS[variant]) throw new Error(`CHOPPER_VARIANT must be one of ${Object.keys(DIRS).join(", ")}`);
  const dir = cacheDir(variant);
  mkdirSync(dir, { recursive: true });
  for (const f of FILES) {
    const p = join(dir, f);
    if (!existsSync(p) || statSync(p).size === 0) await fetchTo(ROOT + DIRS[variant] + f, p);
  }
  const read = (f: string) => JSON.parse(readFileSync(join(dir, f), "utf8"));
  const opts: ort.InferenceSession.SessionOptions = { executionProviders: ["cpu"], graphOptimizationLevel: "all" };
  if (threads > 0) opts.intraOpNumThreads = threads;
  const session = await ort.InferenceSession.create(join(dir, "model.onnx"), opts);
  const tok = new TokenizerAdapter(read("tokenizer.json"), read("tokenizer_config.json"));
  return new Chopper(tok, session, ort, read("chopper_config.json"));
}

export { splitPassages };
