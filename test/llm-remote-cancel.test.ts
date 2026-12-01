/**
 * Fork-only. Caller cancellation reaches the remote server: the connection closes,
 * nothing is retried, and a cancelled call is never reported as an empty result.
 */
import { afterEach, beforeEach, describe, expect, test } from "vitest";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { RemoteLLM } from "../src/llm-remote.js";

type Mode = "hang" | "hang-body" | "error" | "hang-then-ok";

let server: Server;
let base: string;
let mode: Mode;
let requests: number;
let closedByClient: number;
let onRequest: () => void;

beforeEach(async () => {
  requests = 0;
  closedByClient = 0;
  onRequest = () => {};
  server = createServer((req, res) => {
    requests++;
    res.on("close", () => { if (!res.writableFinished) closedByClient++; });
    req.resume().on("end", () => {
      if (mode === "error") { res.writeHead(503); res.end(); }
      else if (mode === "hang-body") { res.writeHead(200, { "Content-Type": "application/json" }); res.write('{"data":['); }
      else if (mode === "hang-then-ok" && requests > 1) {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ model: "m", data: [{ index: 0, embedding: [1, 2] }] }));
      }
      setTimeout(onRequest, 20);
    });
  });
  await new Promise<void>(r => server.listen(0, "127.0.0.1", r));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

afterEach(async () => {
  server.closeAllConnections();
  await new Promise(r => server.close(r));
});

const llm = (opts: { requestTimeoutMs?: number } = {}) =>
  new RemoteLLM({ embedUrl: base, generationUrl: base, ...opts });

const calls: Record<string, (signal: AbortSignal) => Promise<unknown>> = {
  embed: signal => llm().embed("x", { signal }),
  embedBatch: signal => llm().embedBatch(["x"], { signal }),
  rerank: signal => llm().rerank("q", [{ file: "a", text: "a" }], { signal }),
};

async function until(check: () => boolean): Promise<void> {
  for (let i = 0; i < 100 && !check(); i++) await new Promise(r => setTimeout(r, 10));
}

describe.each(Object.keys(calls))("%s", (name) => {
  test.each(["hang", "hang-body"] as Mode[])("abort closes the connection (%s)", async (m) => {
    mode = m;
    const ac = new AbortController();
    const reason = new Error("caller cancelled");
    onRequest = () => ac.abort(reason);
    await expect(calls[name]!(ac.signal)).rejects.toBe(reason);
    await until(() => closedByClient === 1);
    expect(closedByClient).toBe(1);
    expect(requests).toBe(1);
  });

  test("an already-aborted signal sends nothing", async () => {
    mode = "hang";
    const reason = new Error("too late");
    await expect(calls[name]!(AbortSignal.abort(reason))).rejects.toBe(reason);
    expect(requests).toBe(0);
  });

  test("abort during backoff stops the retries", async () => {
    mode = "error";
    const ac = new AbortController();
    const reason = new Error("caller cancelled");
    onRequest = () => ac.abort(reason);
    const start = Date.now();
    await expect(calls[name]!(ac.signal)).rejects.toBe(reason);
    expect(Date.now() - start).toBeLessThan(450); // first backoff is at least 500 ms
    expect(requests).toBe(1);
  });
});

test("a request timeout is still retried", async () => {
  mode = "hang-then-ok";
  const signal = new AbortController().signal;
  const result = await llm({ requestTimeoutMs: 100 }).embed("x", { signal });
  expect(result?.embedding).toEqual([1, 2]);
  expect(requests).toBe(2);
});
