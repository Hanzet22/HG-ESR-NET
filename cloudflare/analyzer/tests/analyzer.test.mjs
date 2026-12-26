import test from "node:test";
import assert from "node:assert/strict";
import worker, { MODELS, validateInput } from "../src/index.mjs";

test("health route is read-only and advertises the requested model stack", async () => {
  const response = await worker.fetch(new Request("https://worker.test/health"), {});
  assert.equal(response.status, 200);
  const body = await response.json();
  assert.equal(body.repo, "Hanzet22/HG-ESR-NET");
  assert.deepEqual(body.models.decisions, ["@cf/cloudflare/clef-omni", "@cf/cloudflare/clef-2"]);
  assert.equal(body.models.analyzer[0], "@cf/mistralai/mistral-small-3.1-24b-instruct");
  assert.equal(body.models.analyzer[1], "@cf/mistral/mistral-7b-instruct-v0.1");
  assert.match(body.note, /deprecated\/removed/i);
});

test("only the configured repository is accepted", () => {
  assert.equal(validateInput({ repo: "Hanzet22/HG-ESR-NET" }).ok, true);
  assert.deepEqual(validateInput({ repo: "someone/else" }), {
    ok: false,
    error: "Only Hanzet22/HG-ESR-NET is enabled for this analyzer.",
  });
});

test("focus is bounded and forceRefresh is strictly boolean", () => {
  const valid = validateInput({ focus: "  inspect tests  ", forceRefresh: "true" });
  assert.equal(valid.ok, true);
  assert.equal(valid.focus, "inspect tests");
  assert.equal(valid.forceRefresh, false);
  assert.equal(validateInput({ focus: "x".repeat(500) }).focus.length, 400);
  assert.equal(validateInput({ focus: 42 }).ok, false);
  assert.equal(
    validateInput({ focus: "   " }).focus,
    "Review repository health, inference reliability, tests, and security.",
  );
});

test("unknown route and unsupported method return explicit errors", async () => {
  const notFound = await worker.fetch(new Request("https://worker.test/nope"), {});
  assert.equal(notFound.status, 404);
  const wrongMethod = await worker.fetch(new Request("https://worker.test/analyze"), {});
  assert.equal(wrongMethod.status, 405);
});

test("malformed JSON is rejected before any model call", async () => {
  const response = await worker.fetch(new Request("https://worker.test/analyze", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: "{invalid",
  }), {});
  assert.equal(response.status, 400);
  assert.match((await response.json()).error, /valid JSON/);
});

test("case-sensitive focus values use distinct KV cache entries", async (t) => {
  const originalFetch = globalThis.fetch;
  t.after(() => { globalThis.fetch = originalFetch; });

  globalThis.fetch = async (url) => {
    const u = String(url);
    if (u === "https://api.github.com/repos/Hanzet22/HG-ESR-NET") {
      return new Response(JSON.stringify({ default_branch: "main", description: "test", stargazers_count: 1, open_issues_count: 0, pushed_at: "2026-12-24T00:00:00Z" }), { status: 200 });
    }
    if (u.includes("/git/trees/")) {
      return new Response(JSON.stringify({ tree: [{ type: "blob", path: "README.md" }], truncated: false }), { status: 200 });
    }
    return new Response("ok", { status: 200 });
  };

  const store = new Map();
  const env = {
    HG_ANALYZER_KV: {
      async get(key, type) {
        const val = store.get(key) ?? null;
        return val && type === "json" ? JSON.parse(val) : val;
      },
      async put(key, value) { store.set(key, value); },
    },
    AI: {
      async run(id) { return { model: id, ok: true }; },
    },
  };

  const post = (focus) => worker.fetch(new Request("https://worker.test/analyze", {
    method: "POST",
    headers: { "content-type": "application/json", "cf-connecting-ip": "198.51.100.1" },
    body: JSON.stringify({ focus }),
  }), env);

  const upper = await post("US");
  assert.equal(upper.status, 200);
  assert.equal(upper.headers.get("x-analyzer-cache"), "MISS");
  assert.equal((await upper.json()).focus, "US");

  const lower = await post("us");
  assert.equal(lower.status, 200);
  assert.equal(lower.headers.get("x-analyzer-cache"), "MISS");
  assert.equal((await lower.json()).focus, "us");

  const upperHit = await post("US");
  assert.equal(upperHit.status, 200);
  assert.equal(upperHit.headers.get("x-analyzer-cache"), "HIT");
  assert.equal((await upperHit.json()).focus, "US");
});
