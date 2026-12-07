import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => ({
  plugins: [
    react(),
    {
      name: "offline-build-assets",
      apply: "build",
      transformIndexHtml: {
        order: "post",
        handler(_html, { bundle }) {
          const assets = Object.keys(bundle ?? {}).filter((name) => name.startsWith("assets/"));
          return [{ tag: "meta", attrs: { name: "travel-build-assets", content: assets.map((name) => `/${name}`).join(" ") } }];
        },
      },
    },
  ],
  build: {
    target: "es2015",
    cssTarget: "chrome69",
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("node_modules/lucide-react")) return "icons";
          if (id.includes("node_modules/react")) return "react-vendor";
          return undefined;
        },
      },
    },
  },
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": loadEnv(mode, ".", "VITE_").VITE_API_TARGET || "http://127.0.0.1:8000",
    },
  },
}));
