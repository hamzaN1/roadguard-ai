import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// In development the API runs on :8000; in Docker, nginx proxies /api to the api service.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { "/api": { target: process.env.ROADGUARD_API_URL ?? "http://localhost:8000" } },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    css: false,
  },
});
