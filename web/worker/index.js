import { AwsClient } from "aws4fetch";
import { createRemoteJWKSet, jwtVerify } from "jose";
import { readCatalog, json } from "./catalog.js";

let keys, issuer;
async function authorized(request, env) {
  const token = request.headers.get("Cf-Access-Jwt-Assertion");
  if (!env.ACCESS_HOST || new URL(request.url).host !== env.ACCESS_HOST) return false;
  if (!token || !env.ACCESS_AUD || !/^[a-z0-9-]+$/.test(env.ACCESS_TEAM || "")) return false;
  const team = "https://" + env.ACCESS_TEAM + ".cloudflareaccess.com";
  if (issuer !== team) {
    keys = createRemoteJWKSet(new URL(team + "/cdn-cgi/access/certs"));
    issuer = team;
  }
  try {
    await jwtVerify(token, keys, {
      issuer: team,
      audience: env.ACCESS_AUD,
      algorithms: ["RS256"],
      requiredClaims: ["exp"],
    });
    return true;
  } catch {
    return false;
  }
}

function reader(env, origin) {
  let client;
  return async (name) => {
    let res;
    if (env.STORAGE === "snapshot") {
      res = await env.ASSETS.fetch(new URL("/_catalog/" + name, origin).href);
    } else if (
      env.STORAGE === "r2" &&
      /^[a-f0-9]{32}$/.test(env.R2_ACCOUNT_ID) &&
      /^[a-z0-9-]{3,63}$/.test(env.R2_BUCKET)
    ) {
      client ||= new AwsClient({
        accessKeyId: env.R2_ACCESS_KEY_ID,
        secretAccessKey: env.R2_SECRET_ACCESS_KEY,
        service: "s3",
        region: "auto",
        retries: 1,
      });
      res = await client.fetch(
        "https://" + env.R2_ACCOUNT_ID + ".r2.cloudflarestorage.com/" + env.R2_BUCKET + "/" + name,
        { redirect: "manual" },
      );
    }
    if (!res?.ok) throw Error("Storage unavailable");
    return res;
  };
}

export async function serve(request, env, get) {
  const url = new URL(request.url);
  if (!["GET", "HEAD"].includes(request.method)) return json({ detail: "Read only" }, 405);
  let response;
  if (url.pathname.startsWith("/api/")) {
    response = await readCatalog(request, get ?? reader(env, url.origin));
  } else if (
    url.pathname === "/" ||
    /^\/assets\/(?:[a-zA-Z0-9_-]+\.(?:js|css)|proximal-icon-[\w-]+\.png)$/.test(url.pathname)
  ) {
    response = await env.ASSETS.fetch(request);
  } else {
    return json({ detail: "Not found" }, 404);
  }
  const headers = new Headers(response.headers);
  headers.set("Cache-Control", "private, no-store");
  headers.set("X-Content-Type-Options", "nosniff");
  headers.set("Referrer-Policy", "no-referrer");
  headers.set(
    "Content-Security-Policy",
    "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
  );
  return new Response(request.method === "HEAD" ? null : response.body, {
    status: response.status,
    headers,
    encodeBody: "manual",
  });
}

export default {
  async fetch(request, env) {
    if (!(await authorized(request, env))) return json({ detail: "Access required" }, 403);
    return serve(request, env);
  },
};
