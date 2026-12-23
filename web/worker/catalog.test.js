import { test } from "node:test";
import assert from "node:assert/strict";
import { gzipSync, gunzipSync } from "node:zlib";
import { readFileSync } from "node:fs";
import Ajv from "ajv";
import worker, { serve } from "./index.js";
import { readCatalog } from "./catalog.js";

const generation = "a".repeat(32),
  h = "b".repeat(64);
const id = "b2e89942-d5a8-4025-b4dd-c60a816bf6f5";
const url = "https://example.org/api/v1/runs";
const demo = {
  schema: 1,
  id,
  started: null,
  machine: "cdac",
  requested: ["asr"],
  status: "partial",
  origin: "demo",
  reported: 1,
  price: 0,
  revision: null,
  trials: [],
};
const objects = {
  "v1/current.json": {
    schema: 1,
    generation,
    lookup: { b2: h },
    pages: [
      { digest: h, count: 1 },
      { digest: "c".repeat(64), count: 10 },
    ],
    count: 11,
  },
  ["v1/lookup/" + h + ".json"]: { [id]: h },
  ["v1/details/" + h + ".json.gz"]: gzipSync(JSON.stringify(demo)),
  ["v1/pages/" + h + ".json"]: [{ id }],
  ["v1/pages/" + "c".repeat(64) + ".json"]: Array.from({ length: 10 }, (_, i) => ({ id: i })),
};
const get = async (name) => {
  const data = objects[name];
  if (!data) throw Error("missing");
  return Buffer.isBuffer(data) ? new Response(data) : Response.json(data);
};
const read = async (suffix) => readCatalog(new Request(url + suffix), get);

test("schema rejects unapproved fields", () => {
  const validator = new Ajv().compile(JSON.parse(readFileSync("../contracts/run.schema.json")));
  assert(validator(demo));
  assert(!validator({ ...demo, log: "private" }));
});
test("pages cover every row once and detect a changed catalog", async () => {
  const first = await (await read("")).json();
  assert.equal(first.rows.length, 10);
  const last = await (await read("?cursor=" + first.older)).json();
  assert.deepEqual(last.rows, [{ id: 9 }]);
  assert.equal(last.older, null);
  assert.equal((await read("?cursor=" + "b".repeat(32) + ".10")).status, 409);
  assert.equal((await read("?cursor=bad")).status, 400);
});
test("detail membership, outage and identity encoding", async () => {
  assert.deepEqual(await (await read("/" + id)).json(), demo);
  assert.equal((await read("/" + id.replace("b2", "b3"))).status, 404);
  assert.equal((await read("/%2e%2e%2fsecret")).status, 404);
  assert.equal(
    (
      await readCatalog(new Request(url), async () => {
        throw Error("down");
      })
    ).status,
    503,
  );
});
test("Worker denies unauthenticated, raw asset and write requests", async () => {
  const env = {
    STORAGE: "snapshot",
    ASSETS: { fetch: (u) => get(new URL(u).pathname.slice("/_catalog/".length)) },
  };
  for (const path of [url, url + "/", "https://example.org/"])
    assert.equal((await worker.fetch(new Request(path), env)).status, 403);
  assert.equal((await serve(new Request("https://example.org/_catalog/v1/current.json"), env)).status, 404);
  assert.equal((await serve(new Request(url, { method: "POST" }), env)).status, 405);
  const response = await serve(new Request(url + "/" + id, { headers: { "Accept-Encoding": "gzip" } }), env);
  assert.equal(response.headers.get("content-encoding"), "gzip");
  assert.deepEqual(JSON.parse(gunzipSync(await response.arrayBuffer())), demo);
});

test("comparison shards use the current catalog and expose generation-bound cursors", async () => {
  const fetchIndex = async (name) => {
    if (name === "v1/current.json") return Response.json({ ...objects[name], count: 2, explore: [h, h] });
    assert.equal(name, "v1/metrics/" + h + ".json.gz");
    return new Response(gzipSync(JSON.stringify([demo])));
  };
  const request = (suffix = "") => readCatalog(new Request(url + "?view=explore" + suffix), fetchIndex);
  const first = await request();
  assert.equal(first.headers.get("x-run-count"), "2");
  assert.deepEqual(await first.json(), [demo]);
  assert.equal(first.headers.get("x-next"), generation + ".1");
  assert.equal((await request("&cursor=" + generation + ".1")).headers.get("x-next"), null);
  assert.equal((await request("&cursor=" + generation + ".2")).status, 400);
  assert.equal((await request("&cursor=" + "c".repeat(32) + ".1")).status, 409);
  assert.equal((await request("&cursor=bogus")).status, 400);
  assert.equal((await (await read("?view=explore")).json()).rows.length, 10);
});
