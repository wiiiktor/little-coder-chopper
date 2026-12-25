// Re-fetch the pages that little-coder's webfetch read in the FRAMES "without" run, chop each one exactly as the
// extension does (same question, passage picking and rendering), and time the chopper on the CPU.
// usage: node bench/prefill/chop_pages.ts <frames_runs/base40 dir> <out.jsonl>
import { readdirSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { join } from "node:path";
import { pickPassages, questionFor, render } from "../../lib.ts";
import { loadChopper, splitPassages } from "../../model.ts";

const [runDir, out] = process.argv.slice(2);
const MIN = 6000, MAXP = Number(process.env.CHOPPER_MAX_PASSAGES ?? 12);

async function webfetch(url: string): Promise<string | null> {          // the same extraction as little-coder's webfetch
  try {
    const res = await fetch(url, { headers: { "User-Agent": "little-coder/0.1" }, redirect: "follow", signal: AbortSignal.timeout(30_000) });
    if (!res.ok) return null;
    const ct = res.headers.get("content-type") || "";
    let text = await res.text();
    if (ct.includes("html")) {
      text = text.replace(/<script[^>]*>[\s\S]*?<\/script>/gi, "").replace(/<style[^>]*>[\s\S]*?<\/style>/gi, "");
      text = text.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
    }
    return text.length > 25_000 ? text.slice(0, 25_000) : text;
  } catch { return null; }
}

const ch = await loadChopper("small", Number(process.env.CHOPPER_THREADS ?? 0));
const rows: any[] = []; const seen = new Set<string>();
for (const q of readdirSync(runDir).sort()) {
  const tc = join(runDir, q, "tool_calls.jsonl");
  if (!existsSync(tc)) continue;
  const request = readFileSync(join(runDir, q, "prompt.txt"), "utf8");
  for (const line of readFileSync(tc, "utf8").split("\n").filter(Boolean)) {
    const c = JSON.parse(line);
    if (c.name?.toLowerCase() !== "webfetch" || !c.args?.url || seen.has(c.args.url)) continue;
    seen.add(c.args.url);
    const text = await webfetch(c.args.url);
    if (!text || text.length < MIN) continue;
    const t0 = performance.now();
    const question = questionFor("webfetch", c.args, request);
    const all = splitPassages(text, 1000, true) as [number, string][];
    const parts = pickPassages(question, all.map((p) => p[1]), MAXP).map((i) => all[i]);
    const res = await ch.run(question, parts.map((p) => p[1]));
    const kept = res.chops.length
      ? render("c1", text, res.chops, parts.map((p) => p[0]), (x: any) => x.passage, false)
      : `[chopper: none matched; the first 1,500 are below.]\n\n${text.slice(0, 1500)}`;
    const ms = performance.now() - t0;
    rows.push({ q, url: c.args.url, chars_in: text.length, chars_out: kept.length, chop_ms: Math.round(ms), full: text, kept });
    console.log(`${q} ${text.length} -> ${kept.length} chars, ${Math.round(ms)} ms`);
  }
}
writeFileSync(out, rows.map((r) => JSON.stringify(r)).join("\n") + "\n");
console.log(`${rows.length} pages`);
