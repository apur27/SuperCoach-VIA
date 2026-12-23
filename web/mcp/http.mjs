// Stateless Streamable HTTP transport: one JSON-RPC message per POST, JSON response.
import { createMcp } from './core.mjs';

const MAX_BODY = 64 * 1024;

export function createHttpHandler(readJson) {
  const mcp = createMcp(readJson);
  const send = (res, status, body, headers = {}) => {
    res.writeHead(status, { 'cache-control': 'no-store', ...headers, ...(body ? { 'content-type': 'application/json' } : {}) });
    res.end(body ? JSON.stringify(body) : undefined);
  };
  const rpcError = (code, message) => ({ jsonrpc: '2.0', id: null, error: { code, message } });

  return async (req, res) => {
    if (req.method !== 'POST') return send(res, 405, null, { allow: 'POST' });
    let size = 0;
    const chunks = [];
    for await (const c of req) {
      size += c.length;
      if (size > MAX_BODY) return send(res, 413, rpcError(-32600, 'Request too large'));
      chunks.push(c);
    }
    let msg;
    try {
      msg = JSON.parse(Buffer.concat(chunks).toString('utf8'));
    } catch {
      return send(res, 400, rpcError(-32700, 'Parse error'));
    }
    if (Array.isArray(msg)) return send(res, 400, rpcError(-32600, 'Batches are not supported'));
    const out = await mcp.handle(msg);
    return out === null ? send(res, 202, null) : send(res, 200, out);
  };
}
