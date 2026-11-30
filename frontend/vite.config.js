import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Vercel sets VERCEL=1; without the API URL the bundle would silently call localhost
if (process.env.VERCEL && !process.env.VITE_API_BASE_URL) {
  throw new Error(
    "VITE_API_BASE_URL is not set. Add your Render backend URL in Vercel > Settings > Environment Variables."
  );
}

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
  },
  test: {
    environment: "jsdom",
    globals: true,
  },
});
