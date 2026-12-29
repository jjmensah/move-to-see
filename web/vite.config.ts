// ==========================================================
// web/vite.config.ts
// ==========================================================
// Build configuration. Relative asset paths let the site run from any host
// or subpath.

import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// ------------------------------------------
// Config
// ------------------------------------------
// React plugin and relative base path. The size warning is raised for
// three.js, which has a file of its own and loads only for the 3D view.
export default defineConfig({
  base: "./",
  plugins: [react()],
  build: { chunkSizeWarningLimit: 650 },
});
