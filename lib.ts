// The parts of the extension that do not need pi: what the chopper is asked, and what the model gets back.

export function textOf(content: any[]): string | null {
  if (!Array.isArray(content) || content.length === 0) return null;
  if (content.some((c) => c?.type !== "text")) return null; // images and mixed results are left alone
  return content.map((c) => c.text ?? "").join("");
}

/** What the chopper should look for: the user's request, plus what the tool call itself says it is after. */
export function questionFor(toolName: string, input: Record<string, unknown>, request: string): string {
  const hint =
    (typeof input?.prompt === "string" && input.prompt) ||
    (toolName === "bash" && typeof input?.command === "string" && `output of: ${input.command}`) ||
    (toolName === "read" && typeof input?.path === "string" && `file ${input.path}`) ||
    "";
  const q = [request.trim(), hint && `(${String(hint).trim()})`].filter(Boolean).join(" ");
  return (q || "What is relevant here?").slice(0, 1200);
}

/** The replacement the model sees: one line saying what happened, then the kept text in its original order. With
 *  `lines`, every kept piece is widened to whole lines (file reads and command output keep their line numbers). */
export function render(
  id: string,
  original: string,
  chops: { start: number; end: number; text: string }[],
  offs: number[],
  passage: (c: any) => number,
  lines = false,
): string {
  let spans = chops
    .map((c) => [offs[passage(c)] + c.start, offs[passage(c)] + c.end] as [number, number])
    .sort((a, b) => a[0] - b[0]);
  if (lines) {
    spans = spans.map(([x, y]) => {
      const a = original.lastIndexOf("\n", x - 1) + 1;
      const e = original.indexOf("\n", y);
      return [a, e < 0 ? original.length : e] as [number, number];
    });
  }
  const merged: [number, number][] = [];
  for (const s of spans) {
    const last = merged[merged.length - 1];
    if (last && s[0] <= last[1] + 1) last[1] = Math.max(last[1], s[1]);
    else merged.push([s[0], s[1]]);
  }
  const kept = merged.reduce((a, [x, y]) => a + (y - x), 0);
  const body = merged.map(([x, y]) => original.slice(x, y).replace(/^\s*\n|\s+$/g, "")).join("\n…\n");
  const pct = ((100 * kept) / Math.max(1, original.length)).toFixed(1);
  return (
    `[chopper: kept ${kept.toLocaleString("en")} of ${original.length.toLocaleString("en")} characters (${pct}%), ` +
    `the parts that match the current request. If you need more, call ChopperFull with id "${id}".]\n\n${body}`
  );
}

/** The k passages that share the most (and rarest) words with the question, in text order: a cheap first stage
 *  (BM25) that caps how much text the chopper reads (CHOPPER_MAX_PASSAGES). k <= 0 keeps every passage. */
export function pickPassages(question: string, texts: string[], k: number): number[] {
  if (k <= 0 || texts.length <= k) return texts.map((_, i) => i);
  const tok = (s: string) => s.toLowerCase().match(/[\p{L}\p{N}]{2,}/gu) ?? [];
  const T = texts.map(tok);
  const avg = T.reduce((a, t) => a + t.length, 0) / T.length || 1;
  const sc = new Array(T.length).fill(0);
  for (const w of new Set(tok(question))) {
    const tf = T.map((t) => t.filter((x) => x === w).length);
    const df = tf.filter((x) => x > 0).length;
    if (!df) continue;
    const idf = Math.log(1 + (T.length - df + 0.5) / (df + 0.5));
    tf.forEach((x, i) => {
      if (x) sc[i] += (idf * x * 2.2) / (x + 1.2 * (0.25 + (0.75 * T[i].length) / avg));
    });
  }
  return [...sc.keys()].sort((a, b) => sc[b] - sc[a] || a - b).slice(0, k).sort((a, b) => a - b);
}
