import type { NextConfig } from 'next';
import path from 'node:path';
const config: NextConfig = {
  ...(process.env.JANE_STANDALONE === '1' ? {output:'standalone' as const} : {}),
  poweredByHeader: false,
  devIndicators: false,
  turbopack: { root: path.resolve(__dirname) },
  outputFileTracingRoot: path.resolve(__dirname),
  async headers() {
    return [{source:'/:path*',headers:[
      {key:'Content-Security-Policy',value:"base-uri 'none'; object-src 'none'; frame-ancestors 'none'; form-action 'self'; img-src 'self' data: blob:; media-src 'self' blob:"},
      {key:'Cross-Origin-Resource-Policy',value:'same-origin'},
      {key:'X-Robots-Tag',value:'noindex, nofollow, noarchive'},
      {key:'X-Content-Type-Options',value:'nosniff'},
      {key:'X-Frame-Options',value:'DENY'},
      {key:'Referrer-Policy',value:'no-referrer'},
      {key:'Permissions-Policy',value:'camera=(), microphone=(), geolocation=()'},
    ]}];
  },
};
export default config;
