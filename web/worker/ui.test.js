import { test } from "node:test";
import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import { JSDOM } from "jsdom";
import { setTimeout as delay } from "node:timers/promises";

test("the built dashboard browses a run, reprices locally and shows the static views", async () => {
  const { window } = new JSDOM('<div id="root"></div>', { url: "http://localhost/" });
  window.scrollTo = () => {};
  window.HTMLDialogElement.prototype.showModal = function () {
    this.open = true;
  };
  window.HTMLDialogElement.prototype.close = function () {
    this.open = false;
  };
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
    model: "Indic-Transcribe-Core",
    dataset: "ReadNet + FLEURS",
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
    if (url === "/api/v1/runs?view=explore")
      return Response.json(
        Array.from({ length: 12 }, (_, i) => ({
          ...row,
          id: i ? "other-" + i : id,
          reported: 1,
          trials: [{ ...trial, loads: [{ ...trial.loads[0], rate: 100 + i }] }],
        })),
        { headers: { "X-Run-Count": "12", "X-Generation": "test" } },
      );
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
  await waitFor("12 of 12 measurements");
  const labels = (selector) => Array.from(document.querySelectorAll(selector), (el) => el.textContent);
  assert.deepEqual(labels("nav a"), ["Run results", "Benchmark data", "Machines"]);
  assert.deepEqual(labels(".switcher button"), ["Charts", "All runs", "Best runs"]);
  assert.equal(document.querySelector('.switcher [aria-pressed="true"]').textContent, "Charts");
  const click = (text) =>
    Array.from(document.querySelectorAll("button"))
      .find((b) => b.textContent === text)
      .click();
  const plot = document.querySelector(".plot svg");
  assert.equal(plot.querySelectorAll("path").length, 12);
  assert(plot.getAttribute("aria-label").includes("Indic-Transcribe-Core"));
  plot.dispatchEvent(new window.KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
  await waitFor("cdac-other-10");
  plot.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
  await waitFor("Run preview");
  assert(document.querySelector("dialog").textContent.includes("cdac-other-10"));
  click("Add to comparison");
  await waitFor("Remove from comparison");
  click("Close");
  await delay(20);
  click("Clear selection");
  await waitFor("Compare (0)");
  const axis = document.querySelector('[aria-label="X axis"]');
  axis.value = "date";
  axis.dispatchEvent(new window.Event("change", { bubbles: true }));
  await waitFor("No points for these axes");
  click("Reset axes");
  await waitFor("12 of 12 measurements");
  click("All runs");
  await waitFor("cdac-831a4341");
  assert.equal(location.hash, "#/results?view=all");
  document.querySelector(".check input").click();
  await waitFor("Compare (1)");
  click("Next");
  await waitFor("cdac-other-10");
  document.querySelector(".check input").click();
  await waitFor("Compare (2)");
  click("Compare (2)");
  await waitFor("+10.0%");
  click("Set baseline");
  await waitFor("-9.1%");
  click("Back to results");
  await waitFor("Clear selection");
  click("Best runs");
  await waitFor("Compare pair");
  click("12 runs");
  await waitFor("12 comparable runs");
  assert.equal(document.querySelector("a.run").textContent, "cdac-other-11");
  click("All runs");
  await waitFor("cdac-831a4341");
  const filter = document.querySelector('[aria-label="All workloads"]');
  filter.value = "ocr";
  filter.dispatchEvent(new window.Event("change", { bubbles: true }));
  await waitFor("No matching runs");
  click("Clear filters");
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
  assert.deepEqual(calls, ["/api/v1/runs?view=explore", "/api/v1/runs/" + id]);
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
