import assert from "node:assert/strict";
import test from "node:test";
import { activeRuns, isActive, startConfirmText, startedBy } from "./runs.js";

const nightly = { id: "cdac-20261216-0100-nightly", status: "running", source: "nightly", user: "nightly" };
const queued = { id: "cdac-20261216-0930", status: "queued", source: "app", user: "sam@example.com" };
const done = { id: "cdac-20261215-1800", status: "done", source: "app", user: "sam@example.com" };

test("queued and running runs are active, whoever started them", () => {
  assert.deepEqual(activeRuns([done, nightly, queued]), [nightly, queued]);
  for (const status of ["done", "partial", "failed", "cancelled"]) assert.equal(isActive({ status }), false);
  assert.deepEqual(activeRuns(undefined), []);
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
