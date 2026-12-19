#!/usr/bin/env node
// Local MCP server over stdio. Usage: node web/mcp/stdio.mjs <release public/ folder>
import { createInterface } from 'node:readline';
import { createMcp } from './core.mjs';
import { fileReader } from './readers.mjs';

const root = process.argv[2] || process.env.SCVIA_RELEASE_DIR;
if (!root) {
  process.stderr.write('usage: node web/mcp/stdio.mjs <release public/ folder>\n');
  process.exit(2);
}
const mcp = createMcp(fileReader(root));
for await (const line of createInterface({ input: process.stdin })) {
  if (!line.trim()) continue;
  let out;
  try {
    out = await mcp.handle(JSON.parse(line));
  } catch {
    out = { jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } };
  }
  if (out) process.stdout.write(JSON.stringify(out) + '\n');
}
