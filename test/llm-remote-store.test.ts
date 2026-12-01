/**
 * Fork-only. The RemoteLLM must satisfy what store.ts and the SDK expect of a
 * LlamaCpp: upstream reads `embedModelName` unconditionally in every vector path.
 */
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createStore } from "../src/index.js";
import { DEFAULT_EMBED_MODEL_URI, getDefaultLlamaCpp, setDefaultLlamaCpp } from "../src/llm.js";
import { RemoteLLM } from "../src/llm-remote.js";
import { initLLMProvider, resetLLMProvider } from "../src/llm-provider.js";
import { generateEmbeddings } from "../src/store.js";

const SERVER_MODEL = "google/embeddinggemma-300m";
const LABEL = "hf:example/label/model.gguf";

let dir: string;
let requests: { url: string; body: any }[];
const savedEnv = { config: process.env.QMD_CONFIG_DIR, embed: process.env.QMD_EMBED_MODEL };

function restore(name: string, value: string | undefined): void {
  if (value === undefined) delete process.env[name];
  else process.env[name] = value;
}

/** Deterministic embedding: one-hot on whether the text mentions "cat". */
function vectorFor(text: string): number[] {
  const v = new Array(8).fill(0.01);
  v[text.includes("cat") ? 0 : 1] = 1;
  return v;
}

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "qmd-remote-"));
  requests = [];
  process.env.QMD_CONFIG_DIR = dir;
  delete process.env.QMD_EMBED_MODEL;
  vi.spyOn(globalThis, "fetch").mockImplementation((async (url: any, init: any) => {
    const body = JSON.parse(init.body);
    requests.push({ url: String(url), body });
    const inputs: string[] = Array.isArray(body.input) ? body.input : [body.input];
    return new Response(JSON.stringify({
      model: body.model,
      data: inputs.map((t, index) => ({ index, embedding: vectorFor(t) })),
    }), { status: 200 });
  }) as any);
});

afterEach(() => {
  vi.restoreAllMocks();
  resetLLMProvider();
  setDefaultLlamaCpp(null);
  restore("QMD_CONFIG_DIR", savedEnv.config);
  restore("QMD_EMBED_MODEL", savedEnv.embed);
  rmSync(dir, { recursive: true, force: true });
});

function useRemote(label?: string): void {
  writeFileSync(join(dir, "index.yml"), [
    "collections: {}",
    "remote:",
    "  embed_url: http://embed.invalid",
    "  generation_url: http://gen.invalid",
    "  models:",
    `    embed: ${SERVER_MODEL}`,
    ...(label ? ["models:", `  embed: ${label}`] : []),
  ].join("\n"));
  initLLMProvider();
}

describe("RemoteLLM.embedModelName", () => {
  test("defaults to the label local embedding uses", () => {
    const llm = new RemoteLLM({ embedUrl: "http://e", generationUrl: "http://g" });
    expect(llm.embedModelName).toBe(DEFAULT_EMBED_MODEL_URI);
  });

  test("comes from top-level models.embed, not remote.models.embed", () => {
    useRemote(LABEL);
    expect(getDefaultLlamaCpp().embedModelName).toBe(LABEL);
  });

  test("the local label is never sent to the server", async () => {
    useRemote(LABEL);
    await getDefaultLlamaCpp().embed("x", { model: LABEL });
    await getDefaultLlamaCpp().embedBatch(["x"], { model: LABEL });
    expect(requests.map(r => r.body.model)).toEqual([SERVER_MODEL, SERVER_MODEL]);
  });
});

describe("SDK store on the remote backend", () => {
  test("embeds and vector-searches through the shared RemoteLLM", async () => {
    useRemote(LABEL);
    const docs = join(dir, "docs");
    const { mkdirSync } = await import("node:fs");
    mkdirSync(docs);
    writeFileSync(join(docs, "cat.md"), "# cat\n\nA cat sat.");
    writeFileSync(join(docs, "dog.md"), "# dog\n\nA dog ran.");

    const store = await createStore({
      dbPath: join(dir, "t.sqlite"),
      config: { collections: { docs: { path: docs, pattern: "**/*.md" } } },
    });
    const shared = getDefaultLlamaCpp();
    const dispose = vi.spyOn(shared, "dispose");
    try {
      expect(store.internal.llm).toBe(shared);
      await store.update();
      await generateEmbeddings(store.internal);
      const labels = store.internal.db.prepare("SELECT DISTINCT model FROM content_vectors").all();
      expect(labels).toEqual([{ model: LABEL }]);

      const hits = await store.searchVector("cat", { limit: 1 });
      expect(hits.map(h => h.displayPath)).toEqual(["docs/cat.md"]);

      const structured = await store.search({ queries: [{ type: "vec", query: "cat" }], rerank: false, limit: 1 });
      expect(structured).toHaveLength(1);
      expect(requests.every(r => r.body.model === SERVER_MODEL)).toBe(true);
    } finally {
      await store.close();
    }
    expect(dispose).not.toHaveBeenCalled();
  });
});
