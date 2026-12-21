import { defineConfig } from "vite";

// Browser build for the HORIZON play interface.
// The engine runs in src/lib/hs/worker.ts, bundled by Vite as a module worker.
export default defineConfig({
  base: "./",
  build: {
    target: "es2022",
    outDir: "dist",
    emptyOutDir: true,
    sourcemap: false,
  },
  worker: {
    format: "es",
  },
});
