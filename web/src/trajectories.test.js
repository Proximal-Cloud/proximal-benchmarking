import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

test("trace table shows observed metrics, page bounds and no raw content", async () => {
  const vite = await createServer({ server: { middlewareMode: true, ws: false, hmr: false, watch: null } });
  try {
    const { TraceTable, default: Trajectories } = await vite.ssrLoadModule("/src/Trajectories.jsx");
    const rows = [{ load_index: 0, session: 1, step: 2, outcome: "timed_out", duration_ms: 127,
      text: "PRIVATE", audio_s: 2, wer: 0.13 }];
    const html = renderToStaticMarkup(createElement(TraceTable, {
      data: { rows, page_size: 20 }, trace: { steps: 21 }, offset: 20,
    }));
    assert.match(html, /timed out/);
    assert.match(html, /13.0%/);
    assert.match(html, /127/);
    assert.match(html, /Steps 21–21 of 21/);
    assert.doesNotMatch(html, /PRIVATE|Input tokens/);
    assert.equal(renderToStaticMarkup(createElement(Trajectories, { benchmarks: [{}] })), "");
  } finally {
    await vite.close();
  }
});
