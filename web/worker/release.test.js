import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { randomBytes } from "node:crypto";
import { exportJWK, generateKeyPair, SignJWT } from "jose";
import Ajv from "ajv";
import worker from "./index.js";
import { total, unitCost } from "../src/cost.js";

const read = (path) => JSON.parse(readFileSync("../contracts/" + path));
const example = read("examples/all-domains.json");
const digest = "a".repeat(64);
const page = {
  ...Object.fromEntries(
    ["id", "machine", "started", "origin", "status", "requested", "price"].map((k) => [k, example[k]]),
  ),
  digest,
  gpu_seconds: 900,
  cost: 0.05,
};
const root = {
  schema: 1,
  generation: "b".repeat(32),
  published: example.started,
  count: 1,
  pages: [{ count: 1, digest }],
  lookup: { [example.id.slice(0, 2)]: digest },
  withdrawn: [],
};

test("the shared contract covers all five workloads and rejects unsafe metrics", () => {
  const ajv = new Ajv();
  const valid = ajv.compile(read("run.schema.json"));
  assert(valid(example));
  assert.deepEqual(total(example.trials, example.price), { seconds: 900, cost: 0.05, incomplete: false });
  const bad = structuredClone(example);
  bad.trials[0].loads[0].completed = -1;
  assert(!valid(bad));
  assert.deepEqual(
    example.trials.map((t) => unitCost(t, t.loads[0], 0.2).toFixed(4)),
    ["0.3333", "0.1667", "0.0019", "1.3889", "1.1111"],
  );
  const catalog = ajv.compile(read("catalog.schema.json"));
  assert(catalog(root));
  assert(!catalog({ ...root, secret: "unexpected" }));
  assert(!catalog({ ...root, count: -1 }));
});

test("production Worker checks signed identity, host and audience before signed S3 reads", async (t) => {
  const env = {
    ACCESS_HOST: "bench.example.org",
    ACCESS_TEAM: "testing",
    ACCESS_AUD: "bench-test",
    STORAGE: "r2",
    R2_ACCOUNT_ID: randomBytes(16).toString("hex"),
    R2_BUCKET: "read-test",
    R2_ACCESS_KEY_ID: randomBytes(16).toString("hex"),
    R2_SECRET_ACCESS_KEY: randomBytes(32).toString("hex"),
  };
  const issuer = "https://testing.cloudflareaccess.com";
  const { publicKey, privateKey } = await generateKeyPair("RS256");
  const jwk = { ...(await exportJWK(publicKey)), kid: "test-key" };
  const reads = [];
  t.mock.method(globalThis, "fetch", async (input) => {
    const req = input instanceof Request ? input : new Request(input);
    if (req.url === issuer + "/cdn-cgi/access/certs") return Response.json({ keys: [jwk] });
    reads.push(req);
    return Response.json(req.url.endsWith("current.json") ? root : [page]);
  });
  async function visit(host = env.ACCESS_HOST, audience = env.ACCESS_AUD, expiration = "2m") {
    const jwt = await new SignJWT({})
      .setProtectedHeader({ alg: "RS256", kid: jwk.kid })
      .setIssuer(issuer)
      .setAudience(audience)
      .setExpirationTime(expiration)
      .sign(privateKey);
    return worker.fetch(
      new Request("https://" + host + "/api/v1/runs", { headers: { "Cf-Access-Jwt-Assertion": jwt } }),
      env,
    );
  }
  assert.equal((await visit("other.example.org")).status, 403);
  assert.equal((await visit(undefined, "invalid")).status, 403);
  assert.equal((await visit(undefined, undefined, 1)).status, 403);
  assert.equal(reads.length, 0);
  const response = await visit();
  assert.equal(response.status, 200);
  const data = await response.json();
  const schema = read("catalog.schema.json");
  assert(new Ajv().compile({ ...schema, $ref: "#/definitions/response" })(data));
  assert.deepEqual(data.rows, [page]);
  assert.equal(reads.length, 2);
  for (const req of reads) {
    assert.equal(req.method, "GET");
    assert.equal(new URL(req.url).host, env.R2_ACCOUNT_ID + ".r2.cloudflarestorage.com");
    assert.match(req.headers.get("Authorization"), /^AWS4-HMAC-SHA256 /);
    assert.equal(req.headers.has("Cf-Access-Jwt-Assertion"), false);
  }
});
