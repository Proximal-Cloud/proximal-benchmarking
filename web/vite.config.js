import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` serves the UI on :5173 and forwards /api to the FastAPI service on :8000.
// `npm run build` writes web/dist, which the FastAPI service serves itself.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": process.env.BENCH_API || "http://127.0.0.1:8000" } },
});
