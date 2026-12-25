// node --test test/  (Node >= 22.18 runs TypeScript directly)
import assert from "node:assert/strict";
import { test } from "node:test";
import { questionFor, render, textOf } from "../lib.ts";
import { loadChopper, splitPassages } from "../model.ts";

const PAGE = `Maria Skłodowska-Curie was born in Warsaw on 7 November 1867, the youngest of five children of Władysław Skłodowski and Bronisława Boguska. Her father taught mathematics and physics.

In 1891 she moved to Paris and enrolled at the Sorbonne, where she earned degrees in physics (1893) and mathematics (1894). There she met Pierre Curie, whom she married in 1895.

The Curies discovered two elements: polonium, named after her native Poland, and radium. In 1903 she shared the Nobel Prize in Physics with Pierre Curie and Henri Becquerel for their work on radioactivity.

In 1911 she received a second Nobel Prize, in Chemistry, for the discovery of polonium and radium and the isolation of radium. She remains the only person to win Nobel Prizes in two different sciences.

During the First World War she developed mobile X-ray units, known as "petites Curies", that served field hospitals near the front. She died in 1934 in Passy, France, of aplastic anaemia, probably caused by long exposure to radiation.`;

test("the chopper keeps the sentence that answers, and little else", async () => {
  const ch = await loadChopper("small");
  const parts = splitPassages(PAGE, 1000, true) as [number, string][];
  const res = await ch.run("Which two elements did the Curies discover?", parts.map((p) => p[1]));
  const kept = res.chops.map((c: any) => c.text).join(" ");
  assert.match(kept, /polonium/);
  assert.match(kept, /radium/);
  assert.ok(kept.length < PAGE.length / 2, `kept ${kept.length} of ${PAGE.length}`);
  assert.equal(res.decision, "ANSWER");
});

test("render keeps whole lines for code and says how much was kept", () => {
  const original = "     1\timport os\n     2\tdef main():\n     3\t    return os.getcwd()\n     4\t# end\n";
  const out = render("c1", original, [{ start: 30, end: 40, text: "" }], [0], () => 0, true);
  assert.match(out, /^\[chopper: kept \d+ of \d+ characters/);
  assert.match(out, /def main\(\):/);
  assert.match(out, /ChopperFull with id "c1"/);
});

test("the question joins the request and the tool's hint", () => {
  assert.equal(questionFor("webfetch", { prompt: "the founding year" }, "When was Acme founded?"),
               "When was Acme founded? (the founding year)");
  assert.equal(questionFor("bash", { command: "cat log.txt" }, ""), "(output of: cat log.txt)");
  assert.equal(textOf([{ type: "image" }]), null);
});

test("pickPassages keeps the pieces that share the question's words, in text order", async () => {
  const { pickPassages } = await import("../lib.ts");
  const texts = ["the weather was fine", "Curie discovered polonium and radium", "a long list of nothing", "radium glows"];
  assert.deepEqual(pickPassages("Which elements did Curie discover, radium?", texts, 2), [1, 3]);
  assert.deepEqual(pickPassages("anything", texts, 0), [0, 1, 2, 3]);
});
