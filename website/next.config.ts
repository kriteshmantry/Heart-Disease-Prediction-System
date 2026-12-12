import type { NextConfig } from "next";

// The browser calls /api/* on this site; Next forwards it to the Python prediction API (no CORS needed).
const API_URL = process.env.API_URL ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  turbopack: { root: __dirname },   // a stray package-lock.json in the home folder confuses root detection
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API_URL}/:path*` }];
  },
};

export default nextConfig;
