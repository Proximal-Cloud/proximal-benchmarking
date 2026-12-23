import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import MarkdownIt from "markdown-it";
import { parse } from "yaml";
import { readFileSync, existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { execFileSync } from "node:child_process";
import { readCatalog } from "./worker/catalog.js";

function references() {
  const revision = execFileSync("git", ["rev-parse", "HEAD"], { encoding: "utf8" }).trim();
  const base = "https://github.com/Proximal-Cloud/proximal-benchmarking/blob/" + revision + "/";
  const md = new MarkdownIt({ html: false });
  const sections = [];
  const tokens = md.parse(readFileSync("../docs/datasets/README.md", "utf8"), {});
  for (const [i, token] of tokens.entries()) {
    if (token.type === "heading_open" && token.tag === "h2") {
      token.attrSet("id", "section-" + sections.length);
      sections.push(tokens[i + 1].content);
    }
    for (const c of token.children || []) {
      if (c.type !== "link_open") continue;
      const url = new URL(c.attrGet("href"), base + "docs/datasets/README.md");
      if (url.protocol !== "https:") throw Error("Unapproved dataset link");
      c.attrSet("href", url.href);
      c.attrSet("rel", "noreferrer");
    }
  }
  const registry = parse(readFileSync("../config/spec.yaml", "utf8")).machines;
  const machines = Object.entries(registry).map(([id, m]) => {
    const { name, gpu_type, gpu_count, memory_gb, host, placeholder } = m.display || {};
    return {
      id,
      name: name || id,
      gpu_type,
      gpu_count,
      memory_gb,
      host,
      placeholder,
      price: m.usd_per_gpu_hour,
    };
  });
  return {
    machines,
    sections,
    html: md.renderer.render(tokens, md.options, {}),
    spec: base + "config/spec.yaml",
  };
}

// This local-only adapter never enters the deployed Worker.
function localCatalog(server, preview = false) {
  const dir = resolve(
    process.env.BENCH_CATALOG ||
      (preview && existsSync("dist/_catalog") ? "dist/_catalog" : "../.bench-publish/catalog"),
  );
  server.middlewares.use(async (req, res, next) => {
    const url = new URL(req.url, "http://localhost");
    if (url.pathname.startsWith("/_catalog")) {
      res.writeHead(404);
      res.end();
      return;
    }
    if (!url.pathname.startsWith("/api/")) return next();
    const request = new Request(url, { method: req.method });
    const response = await readCatalog(
      request,
      async (key) => new Response(await readFile(resolve(dir, key))),
    );
    res.writeHead(response.status, Object.fromEntries(response.headers));
    res.end(Buffer.from(await response.arrayBuffer()));
  });
}

export default defineConfig({
  plugins: [
    react(),
    {
      name: "local-catalog",
      configureServer: localCatalog,
      configurePreviewServer: (server) => localCatalog(server, true),
    },
  ],
  define: { __REFERENCE__: JSON.stringify(references()) },
  server: {
    fs: { deny: [".env", ".env.*", "**/*.pem", "**/.git/**", "**/_catalog/**", "**/.bench-publish/**"] },
  },
});
