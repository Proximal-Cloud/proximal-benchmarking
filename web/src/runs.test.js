import assert from "node:assert/strict";
import test from "node:test";
import { activeRuns, isActive, startConfirmText, startedBy, waitingFor } from "./runs.js";

const nightly = { id: "cdac-20261216-0100-nightly", status: "running", source: "nightly", user: "nightly" };
const queued = { id: "cdac-20261216-0930", status: "queued", source: "app", user: "sam@example.com" };
const done = { id: "cdac-20261215-1800", status: "done", source: "app", user: "sam@example.com" };

test("queued and running runs are active, whoever started them", () => {
  assert.deepEqual(activeRuns([done, nightly, queued]), [nightly, queued]);
  for (const status of ["done", "partial", "failed", "cancelled"]) assert.equal(isActive({ status }), false);
  assert.deepEqual(activeRuns(undefined), []);
});

test("a queued run says which GPUs and model servers it waits for", () => {
  assert.equal(waitingFor({ status: "queued" }), "");
  assert.equal(waitingFor({ waiting_for: ["0"] }), " for GPU 0 (another job is using it)");
  assert.equal(waitingFor({ waiting_for: [], waiting_for_servers: ["gemma31b-w4"] }), " for the gemma31b-w4 model server (another job is using it)");
  assert.equal(waitingFor({ waiting_for: ["0", "1"], waiting_for_servers: ["gemma31b-w4"] }),
    " for GPU 0, 1 and the gemma31b-w4 model server (another job is using them)");
});

test("a run says who started it", () => {
  assert.equal(startedBy(nightly), "the nightly schedule");
  assert.equal(startedBy(queued), "sam@example.com");
  assert.equal(startedBy({ source: "cli", user: null }), "the command line");
});

test("starting a run asks first only when another is active", () => {
  assert.equal(startConfirmText([]), null);
  const one = startConfirmText([nightly]);
  assert.match(one, /^A run is already active/);
  assert.match(one, /cdac-20261216-0100-nightly \(running, started by the nightly schedule\)/);
  assert.match(one, /waits in the queue/);
  const two = startConfirmText([nightly, queued]);
  assert.match(two, /^2 runs are already active/);
  assert.match(two, /cdac-20261216-0930 \(queued, started by sam@example.com\)/);
});
