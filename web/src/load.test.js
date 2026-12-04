import assert from "node:assert/strict";
import test from "node:test";
import { createRequestGate, nextLoadState, runGuarded, viewFor } from "./load.js";

test("two requests resolved in reverse order keep the later run", async () => {
  const gate = createRequestGate();
  let releaseA;
  let releaseB;
  const pendingA = new Promise((resolve) => {
    releaseA = () => resolve({ run: "A" });
  });
  const pendingB = new Promise((resolve) => {
    releaseB = () => resolve({ run: "B" });
  });
  const first = runGuarded(gate, () => pendingA, "/api/runs/A/detail");
  const second = runGuarded(gate, () => pendingB, "/api/runs/B/detail");
  releaseB();
  releaseA();
  const [a, b] = await Promise.all([first, second]);
  assert.equal(a.stale, true);
  assert.deepEqual(b.data, { run: "B" });
});

test("a url change clears the previous run and a late response cannot restore it", () => {
  let state = { data: { run: "A" }, error: null, loading: false };
  state = nextLoadState(state, { type: "url", url: "/api/runs/B/detail" });
  assert.equal(state.data, null);
  assert.equal(state.loading, true);
  state = nextLoadState(state, { data: { run: "B" } });
  state = nextLoadState(state, { stale: true, data: { run: "A" } });
  assert.deepEqual(state.data, { run: "B" });
});

test("data loaded for one run is never shown under another run's address", () => {
  let state = nextLoadState({ url: "", data: null, error: null, loading: false }, { type: "url", url: "/api/runs/A/detail" });
  state = nextLoadState(state, { data: { run: "A" } });
  assert.deepEqual(viewFor(state, "/api/runs/A/detail").data, { run: "A" });
  const early = viewFor(state, "/api/runs/B/detail"); // the render before the effect clears the state
  assert.equal(early.data, null);
  assert.equal(early.loading, true);
  assert.equal(viewFor(state, "").loading, false);
});
