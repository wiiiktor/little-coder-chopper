import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { pickPassages, questionFor, render, textOf } from "./lib.ts";
import { loadChopper, splitPassages } from "./model.ts";

// chopper: long tool results reach the model as the exact sentences the current task needs.
//
// Why: a small local model's context window fills up fast. One WebFetch returns up to 25K characters of page text,
// a big file read or a noisy command can return more, and most of it has nothing to do with the question. The
// chopper (github.com/wiiiktor/chopper_demo, MIT) is a 0.14B encoder that reads the question together with the
// text in one pass and keeps only the sentences that help, word for word: no rewriting, so every kept sentence can be
// traced back. It runs here as ONNX on the CPU, so it does not take memory from the model on the GPU.
//
// What happens: when a result of one of CHOPPER_TOOLS is longer than CHOPPER_MIN_CHARS, it is replaced by the kept
// sentences plus one line saying how much was kept. The question the chopper reads is the user's latest request,
// plus the tool's own hint when it has one (WebFetch's `prompt`, the bash command, the file path). Nothing is lost:
// the full text is stored, and the ChopperFull tool returns it (in pages) whenever the quotes are not enough.
//
// Settings (environment):
//   CHOPPER_TOOLS      tools whose results are chopped (default: webfetch,read,bash,BrowserExtract)
//   CHOPPER_MIN_CHARS  shorter results are left alone (default 6000; BrowserExtract chunks are 2,000)
//   CHOPPER_VARIANT    small (0.14B, default) or base (0.31B, slower, a little more accurate)
//   CHOPPER_THREADS    CPU threads for the model (default: onnxruntime's choice)
//   CHOPPER_MAX_PASSAGES  read at most this many ~1,000-character pieces, the ones sharing most words with the
//                      question (default 12: a 25K-character page in ~5 s instead of ~18 s; 0 = read all of it)
//   CHOPPER_OFF=1      load but leave every result untouched (to measure without it)

const TOOLS = new Set(
  (process.env.CHOPPER_TOOLS ?? "webfetch,read,bash,BrowserExtract").split(",").map((t) => t.trim().toLowerCase()).filter(Boolean),
);
const MIN_CHARS = Number(process.env.CHOPPER_MIN_CHARS ?? 6000);
const VARIANT = process.env.CHOPPER_VARIANT ?? "small";
const THREADS = Number(process.env.CHOPPER_THREADS ?? 0);
const MAX_PASSAGES = Number(process.env.CHOPPER_MAX_PASSAGES ?? 12); // 0 = read every passage
const PAGE = 8000; // characters ChopperFull returns per call
const LINES = new Set(["read", "bash"]); // results kept in whole lines (code, logs) rather than sentences

type Kept = { tool: string; text: string; question: string };
const store = new Map<string, Kept>();
const stats = { results: 0, chars_in: 0, chars_out: 0, ms: 0, empty: 0, full_calls: 0 };
let chopperP: Promise<any> | null = null;
let lastRequest = "";
let enabled = process.env.CHOPPER_OFF !== "1";

function chopper(): Promise<any> {
  chopperP ??= loadChopper(VARIANT, THREADS);
  return chopperP;
}

export default function (pi: ExtensionAPI) {
  // the user's latest request is what the chopper reads tool results against
  pi.on("before_agent_start", async (event: any) => {
    if (event?.messageType === undefined || event.messageType === "user") {
      if (typeof event?.prompt === "string" && event.prompt.trim()) lastRequest = event.prompt;
    }
  });

  pi.on("tool_result", async (event: any) => {
    if (!enabled || event.isError) return;
    const name = String(event.toolName ?? "");
    if (!TOOLS.has(name.toLowerCase()) || name === "ChopperFull") return;
    const text = textOf(event.content);
    if (text === null || text.length < MIN_CHARS) return;
    const t0 = Date.now();
    try {
      const ch = await chopper();
      const question = questionFor(name.toLowerCase(), event.input ?? {}, lastRequest);
      const all = splitPassages(text, 1000, true) as [number, string][];
      const parts = pickPassages(question, all.map((p) => p[1]), MAX_PASSAGES).map((i) => all[i]);
      const offs = parts.map((p) => p[0]);
      const res = await ch.run(question, parts.map((p) => p[1]));
      const id = `c${store.size + 1}`;
      store.set(id, { tool: name, text, question: lastRequest });
      stats.results++;
      stats.chars_in += text.length;
      stats.ms += Date.now() - t0;
      let out: string;
      if (!res.chops.length) {
        // nothing looked relevant: show the start of the text rather than nothing, and say so
        stats.empty++;
        out =
          `[chopper: none of these ${text.length.toLocaleString("en")} characters matched the current request; ` +
          `the first 1,500 are below. The full text is kept: call ChopperFull with id "${id}".]\n\n${text.slice(0, 1500)}`;
      } else {
        out = render(id, text, res.chops, offs, (c) => c.passage, LINES.has(name.toLowerCase()));
      }
      stats.chars_out += out.length;
      return { content: [{ type: "text", text: out }] };
    } catch (e: any) {
      // a chopper failure must never cost the model its result
      console.error(`[chopper] ${e?.message ?? e}`);
      return;
    }
  });

  pi.registerTool({
    name: "ChopperFull",
    label: "ChopperFull",
    description:
      "Return the full text of a tool result that the chopper cut down (the id is in the [chopper: …] line), " +
      `${PAGE.toLocaleString("en")} characters at a time. Use it when the kept sentences are not enough.`,
    parameters: Type.Object({
      id: Type.String({ description: 'The id from the [chopper: …] line, like "c3"' }),
      offset: Type.Optional(Type.Number({ description: "Character to start from (default 0)" })),
    }),
    async execute(_id: string, { id, offset }: { id: string; offset?: number }) {
      const k = store.get(id);
      if (!k) {
        return { content: [{ type: "text", text: `No chopped result with id "${id}" in this session.` }], details: {} };
      }
      stats.full_calls++;
      const a = Math.max(0, Math.floor(offset ?? 0));
      const b = Math.min(k.text.length, a + PAGE);
      const more = b < k.text.length ? ` Call again with offset ${b} for the next part.` : " This is the end.";
      return {
        content: [{ type: "text", text: `[full ${k.tool} result ${id}: characters ${a}-${b} of ${k.text.length}.${more}]\n\n${k.text.slice(a, b)}` }],
        details: {},
      };
    },
  });

  pi.registerCommand("chopper", {
    description: "Chopper statistics; /chopper off or /chopper on",
    handler: async (args: string, ctx: any) => {
      const a = (args ?? "").trim();
      if (a === "off" || a === "on") enabled = a === "on";
      const saved = stats.chars_in - stats.chars_out;
      ctx.ui.notify(
        `chopper ${enabled ? "on" : "off"} (${VARIANT}) · ${stats.results} results cut, ` +
          `${stats.chars_in.toLocaleString("en")} → ${stats.chars_out.toLocaleString("en")} characters ` +
          `(${saved.toLocaleString("en")} saved) · ${stats.results ? Math.round(stats.ms / stats.results) : 0} ms each · ` +
          `${stats.full_calls} ChopperFull calls`,
        "info",
      );
    },
  });
}

export { stats, store };
