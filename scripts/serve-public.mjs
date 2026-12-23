import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'public');
const host = '127.0.0.1';
const port = Number(process.env.PORT || 4173);
const mimeTypes = new Map([
  ['.css', 'text/css; charset=utf-8'],
  ['.html', 'text/html; charset=utf-8'],
  ['.ico', 'image/x-icon'],
  ['.js', 'text/javascript; charset=utf-8'],
  ['.json', 'application/json; charset=utf-8'],
  ['.mp4', 'video/mp4'],
  ['.png', 'image/png'],
  ['.svg', 'image/svg+xml'],
  ['.woff', 'font/woff'],
  ['.xml', 'application/xml; charset=utf-8']
]);

function resolveRequest(requestUrl) {
  const pathname = decodeURIComponent(new URL(requestUrl, `http://${host}`).pathname);
  const relative = pathname.replace(/^\/+/, '');
  let candidate = path.resolve(root, relative);
  if (candidate !== root && !candidate.startsWith(`${root}${path.sep}`)) return null;
  if (pathname.endsWith('/')) candidate = path.join(candidate, 'index.html');
  if (!path.extname(candidate) && !fs.existsSync(candidate)) candidate = path.join(candidate, 'index.html');
  return candidate;
}

const server = http.createServer((request, response) => {
  let filePath;
  try {
    filePath = resolveRequest(request.url || '/');
  } catch {
    response.writeHead(400).end('Bad request');
    return;
  }

  if (!filePath || !fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
    response.writeHead(404).end('Not found');
    return;
  }

  const size = fs.statSync(filePath).size;
  const extension = path.extname(filePath).toLowerCase();
  const headers = {
    'Content-Type': mimeTypes.get(extension) || 'application/octet-stream',
    'Content-Length': size,
    'Cache-Control': 'no-store'
  };
  if (extension === '.mp4') {
    // Browsers probe the header and seek with single, inclusive byte ranges.
    headers['Accept-Ranges'] = 'bytes';
    const range = /^bytes=(\d*)-(\d*)$/.exec(request.headers.range || '');
    if (request.method === 'GET' && range && (range[1] || range[2])) {
      const start = range[1] ? Number(range[1]) : Math.max(0, size - Number(range[2]));
      const end = range[1] && range[2] ? Math.min(size - 1, Number(range[2])) : size - 1;
      if (start > end || start >= size) {
        response.writeHead(416, { 'Content-Range': `bytes */${size}` }).end();
        return;
      }
      headers['Content-Range'] = `bytes ${start}-${end}/${size}`;
      headers['Content-Length'] = end - start + 1;
      response.writeHead(206, headers);
      fs.createReadStream(filePath, { start, end }).pipe(response);
      return;
    }
  }
  response.writeHead(200, headers);
  if (request.method === 'HEAD') return response.end();
  fs.createReadStream(filePath).pipe(response);
});

server.listen(port, host, () => {
  console.log(`Serving public/ at http://${host}:${port}`);
});
