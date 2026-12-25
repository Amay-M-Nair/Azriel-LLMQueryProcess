import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The page and the API share one address. In development Vite passes the API's paths to
// FastAPI on port 8000 (uvicorn api.app:app --port 8000, from server/).
const API = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/ask": API, "/filings": API },
  },
});
