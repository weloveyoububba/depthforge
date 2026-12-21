import { createReadStream, existsSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import path from 'node:path';
import { handleItemLookup } from './server/itemLookup';

/** Serves the built app plus its one server feature, the item size lookup. Used when the app is published. */
const root = path.resolve(process.cwd(), 'dist');
const TYPES: Record<string, string> = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.json': 'application/json',
  '.webmanifest': 'application/manifest+json', '.wasm': 'application/wasm', '.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg',
  '.ico': 'image/x-icon', '.woff2': 'font/woff2',
};

createServer(async (req, res) => {
  if (await handleItemLookup(req, res)) return;
  let file = root;
  try {
    file = path.normalize(path.join(root, decodeURIComponent((req.url ?? '/').split('?')[0])));
  } catch {
    // An unreadable address gets the app's front page
  }
  const inside = file === root || file.startsWith(root + path.sep);
  if (!inside || !existsSync(file) || !statSync(file).isFile()) file = path.join(root, 'index.html');
  res.setHeader('content-type', TYPES[path.extname(file)] ?? 'application/octet-stream');
  res.setHeader('cache-control', file.includes(`${path.sep}assets${path.sep}`) ? 'public, max-age=31536000, immutable' : 'no-cache');
  createReadStream(file).on('error', () => res.destroy()).pipe(res);
}).listen(Number(process.env.PORT) || 3000, '0.0.0.0');
