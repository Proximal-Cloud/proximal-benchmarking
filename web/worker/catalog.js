// The same reader handles local exports, a Worker asset snapshot and private R2.
const idPattern = /^[a-f0-9]{8}-[a-f0-9]{4}-[45][a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/;
function object(kind, digest) {
  if (!/^[0-9a-f]{64}$/.test(digest)) throw Error("Invalid index");
  return "v1/" + kind + "/" + digest + ".json" + (kind === "details" || kind === "metrics" ? ".gz" : "");
}

export function json(value, status = 200) {
  return Response.json(value, { status, headers: { "Cache-Control": "private, no-store" } });
}

async function list(url, root, get) {
  const cursor = url.searchParams.get("cursor");
  let offset = 0;
  if (cursor) {
    if (!/^[a-f0-9]{32}\.\d{1,9}$/.test(cursor)) return json({ detail: "Invalid cursor" }, 400);
    const [generation, position] = cursor.split(".");
    if (generation !== root.generation)
      return json({ detail: "New results available. Return to the latest runs." }, 409);
    offset = Number(position);
    if (offset % 10 || offset >= root.count) return json({ detail: "Invalid page" }, 400);
  }
  const rows = [];
  let start = 0;
  for (const page of root.pages) {
    const end = start + page.count;
    if (end > offset && start < offset + 10) {
      const data = await (await get(object("pages", page.digest))).json();
      rows.push(...data.slice(Math.max(0, offset - start), offset + 10 - start));
    }
    start = end;
    if (start >= offset + 10) break;
  }
  if (rows.length !== Math.min(10, root.count - offset)) throw Error("Incomplete catalog");
  const at = (i) => (i < 0 || i >= root.count ? null : root.generation + "." + i);
  return json({
    count: root.count,
    published: root.published,
    rows,
    offset,
    older: at(offset + 10),
    newer: at(offset - 10),
  });
}

function compressed(request, file, headers) {
  if (/\bgzip\b/.test(request.headers.get("accept-encoding") || "")) {
    headers["Content-Encoding"] = "gzip";
    return new Response(file.body, { headers, encodeBody: "manual" });
  }
  return new Response(file.body.pipeThrough(new DecompressionStream("gzip")), { headers });
}

async function explore(request, url, root, get) {
  const cursor = url.searchParams.get("cursor");
  if (cursor && !/^[a-f0-9]{32}\.\d{1,9}$/.test(cursor)) return json({ detail: "Invalid cursor" }, 400);
  if (cursor && cursor.split(".")[0] !== root.generation)
    return json({ detail: "Results changed while loading. Refresh to see the latest runs." }, 409);
  const i = cursor ? Number(cursor.split(".")[1]) : 0;
  if (!root.count && !cursor) return json({ rows: [], count: 0, published: root.published });
  if (!root.explore[i]) return json({ detail: "Invalid page" }, 400);
  const headers = {
    "Content-Type": "application/json",
    "Cache-Control": "private, no-store",
    "X-Run-Count": String(root.count),
    "X-Published": root.published,
    "X-Generation": root.generation,
  };
  if (i + 1 < root.explore.length) headers["X-Next"] = root.generation + "." + (i + 1);
  return compressed(request, await get(object("metrics", root.explore[i])), headers);
}

export async function readCatalog(request, get) {
  if (!["GET", "HEAD"].includes(request.method)) return json({ detail: "Read only" }, 405);
  const url = new URL(request.url);
  const base = "/api/v1/runs";
  const id = url.pathname.slice(base.length + 1);
  const missing = () => json({ detail: "Run not found" }, 404);
  if (url.pathname !== base && (!url.pathname.startsWith(base + "/") || !idPattern.test(id)))
    return missing();
  try {
    const root = await (await get("v1/current.json")).json();
    if (root.schema !== 1 || !Array.isArray(root.pages)) throw Error("Unknown catalog");
    if (!id && url.searchParams.get("view") === "explore" && root.explore)
      return await explore(request, url, root, get);
    if (!id) return await list(url, root, get);
    const partition = root.lookup[id.slice(0, 2)];
    if (!partition) return missing();
    const digest = (await (await get(object("lookup", partition))).json())[id];
    if (!digest) return missing();
    const file = await get(object("details", digest));
    const headers = {
      "Content-Type": "application/json",
      "Cache-Control": "private, no-store",
      ETag: '"' + digest + '"',
    };
    return compressed(request, file, headers);
  } catch {
    return json({ detail: "Catalog unavailable. Check the publisher and retry." }, 503);
  }
}
