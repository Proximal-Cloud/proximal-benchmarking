// Run inside tests/check_mock_r2.py against the live local Worker and two synthetic records.
import assert from "node:assert/strict";
import { setTimeout as delay } from "node:timers/promises";
import { readFileSync } from "node:fs";
import { JSDOM } from "jsdom";

const base = process.argv[2];
assert.match(base, /^http:\/\/127\.0\.0\.1:\d+$/);
const { window } = new JSDOM(await (await fetch(base)).text(), { url: base + "/#/results" });
window.scrollTo = () => {};
const requests = [];
const localFetch = globalThis.fetch;
Object.assign(globalThis, {
  window,
  MutationObserver: window.MutationObserver,
  HTMLElement: window.HTMLElement,
  document: window.document,
  location: window.location,
  history: window.history,
  fetch(path, options) {
    assert.equal(new URL(path, base).origin, base);
    requests.push(path);
    return localFetch(new URL(path, base), options);
  },
});
const script = document.querySelector("script[type=module]").getAttribute("src");
assert.match(script, /^\/assets\/[\w-]+\.js$/);
assert.equal(await (await fetch(script)).text(), readFileSync("dist" + script, "utf8"));
await import("../dist" + script);
async function waitFor(text) {
  for (let i = 0; i < 200; i++) {
    if (document.body.textContent.includes(text)) return;
    await delay(15);
  }
  assert.fail("Dashboard did not render " + text);
}

await waitFor("Each point is one load");
assert.equal(document.querySelector(".switcher button").textContent, "Charts");
document.querySelectorAll(".switcher button")[1].click();
await waitFor("Newest first");
const icon = document.querySelector('link[rel="icon"]').getAttribute("href");
assert.match(icon, /^\/assets\/proximal-icon-[\w-]+\.png$/);
assert.equal(document.querySelector(".brand img").getAttribute("src"), icon);
const image = await localFetch(new URL(icon, base));
assert.equal(image.status, 200);
assert.match(image.headers.get("content-type"), /^image\/png/);
assert.deepEqual(Buffer.from(await image.arrayBuffer()), readFileSync("src/proximal-icon.png"));
assert.equal(document.querySelectorAll("a.run").length, 2);
document.querySelectorAll(".check input")[0].click();
await waitFor("Compare (1)");
document.querySelectorAll(".check input")[1].click();
await waitFor("Compare (2)");
document.querySelector(".primary").click();
await waitFor("Some settings differ");
assert(document.querySelector(".comparison select"));
document.querySelector(".subline button").click();
await waitFor("Clear selection");
document.querySelectorAll("a.run")[1].click();
await waitFor("Detailed results");
await waitFor("$0.0500");
const controls = [...document.querySelectorAll(".tabs button")];
assert.equal(controls.length, 5);
for (const button of controls) {
  button.click();
  await delay(20);
  assert.equal(button.getAttribute("aria-pressed"), "true");
}
const price = document.querySelector("#gpu-price");
Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set.call(price, "0.4");
price.dispatchEvent(new window.Event("input", { bubbles: true }));
await waitFor("$0.1000");
document.querySelector(".price-input button").click();
await waitFor("$0.0500");
assert.equal(requests.length, 3);
document.querySelector(".back").click();
await waitFor("Partial");
assert.equal(document.querySelectorAll("a.run").length, 2);
window.close();
