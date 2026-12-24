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
