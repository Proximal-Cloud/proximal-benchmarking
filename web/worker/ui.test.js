import { test } from "node:test";
import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import { JSDOM } from "jsdom";
import { setTimeout as delay } from "node:timers/promises";

test("the built dashboard browses a run, reprices locally and shows the static views", async () => {
  const { window } = new JSDOM('<div id="root"></div>', { url: "http://localhost/#/results" });
  window.scrollTo = () => {};
  Object.assign(globalThis, {
    window,
    MutationObserver: window.MutationObserver,
    HTMLElement: window.HTMLElement,
    document: window.document,
    location: window.location,
    history: window.history,
  });
  const id = "831a4341-6739-4e2f-bc55-84e86ad110c6";
  const trial = {
    id,
    repeat: 1,
    domain: "asr",
    mode: "served_asr",
    selected: 0,
    loads: [
      {
        axis: "clients",
        load: 44,
        rate: 447.58277,
        seconds: 56.859293,
        gpus: 1,
        p95: 1.833272,
        issued: 1788,
        completed: 1788,
        wer: 0,
      },
    ],
  };
  const row = { id, machine: "cdac", status: "done", requested: ["asr"], origin: "native", price: 0.2 };
  const calls = [];
  globalThis.fetch = async (url) => {
    calls.push(url);
    if (url === "/api/v1/runs") return Response.json({ count: 1, offset: 0, rows: [row] });
    if (url === "/api/v1/runs/" + id)
      return Response.json({
        ...row,
        reported: 1,
        trials: [trial],
        attempts: [{ domain: "asr", repeat: 1, state: "done", wall_seconds: 85 }],
      });
    throw Error("Unexpected request");
  };
  const entry = readdirSync("dist/assets").find((f) => f.endsWith(".js"));
  await import("../dist/assets/" + entry);
  async function waitFor(text) {
    for (let i = 0; i < 100; i++) {
      if (document.body.textContent.includes(text)) return;
      await delay(10);
    }
    assert.fail("Missing " + text + " in " + document.body.textContent.slice(0, 300));
  }
  await waitFor("cdac-831a4341");
  document.querySelector("a.run").click();
  await waitFor("$0.0074");
  document.querySelector(".attempts summary").click();
  assert(document.querySelector(".attempts").open);
  await waitFor("1 min 25 s");
  const price = document.querySelector("input");
  function setPrice(value) {
    Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set.call(price, value);
    price.dispatchEvent(new window.Event("input", { bubbles: true }));
  }
  setPrice("-0.2");
  await waitFor("Enter a price of zero or more.");
  assert.equal(price.getAttribute("aria-invalid"), "true");
  setPrice("0.4");
  await waitFor("$0.0149");
  assert.equal(price.getAttribute("aria-invalid"), "false");
  Array.from(document.querySelectorAll("button"))
    .find((b) => b.textContent === "Reset")
    .click();
  await waitFor("$0.0074");
  document.querySelector('a[href="#/machine"]').click();
  await waitFor("Intel Arc Pro B70");
  document.querySelector('a[href="#/data"]').click();
  await waitFor("Benchmark datasets and models");
  assert.deepEqual(calls, ["/api/v1/runs", "/api/v1/runs/" + id]);
  let finish;
  globalThis.fetch = () =>
    new Promise((resolve) => {
      finish = resolve;
    });
  document.querySelector('a[href="#/results"]').click();
  await waitFor("Loading runs");
  finish(Response.json({ detail: "Catalog unavailable" }, { status: 503 }));
  await waitFor("Catalog unavailable");
  globalThis.fetch = async () => Response.json({ count: 0, offset: 0, rows: [] });
  document.querySelector('[role="alert"] button').click();
  await waitFor("No published runs");
  assert(!document.querySelector('[role="alert"]'));
  window.close();
});
