// Start the built frontend and local API; the shared launcher owns shutdown.
process.argv.push('--production');
await import('./dev.mjs');
