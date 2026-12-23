// Development entry point only. Production always starts at index.js.
import { serve } from "./index.js";

export default {
  async fetch(request, env) {
    if (new URL(request.url).hostname !== "127.0.0.1" || !env.LOCAL_BUCKET) {
      return new Response("Local preview only", { status: 403 });
    }
    let reads = 0;
    const response = await serve(request, env, async (key) => {
      reads++;
      const object = await env.LOCAL_BUCKET.get(key);
      if (!object) throw Error("Missing catalog object");
      return new Response(object.body);
    });
    const headers = new Headers(response.headers);
    headers.set("X-Mock-R2-Reads", String(reads));
    return new Response(response.body, { status: response.status, headers, encodeBody: "manual" });
  },
};
