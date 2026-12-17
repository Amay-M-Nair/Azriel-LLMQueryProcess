import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the page calls /api/..., which Vite passes to FastAPI on port 8000
// (uvicorn api.app:app --port 8000, from server/). A deployed build is pointed at the
// service with VITE_API_URL instead (9.4).
const API = process.env.API_PROXY_TARGET ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: API, changeOrigin: true, rewrite: (path) => path.replace(/^\/api/, "") },
    },
  },
});
