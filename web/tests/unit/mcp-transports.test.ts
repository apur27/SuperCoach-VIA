import { spawn } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { join, resolve } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { createHttpHandler } from '../../mcp/http.mjs';
import { fileReader, originReader, siteReader } from '../../mcp/readers.mjs';

const ROOT = resolve(__dirname, '../fixtures/demo-release');
const STDIO = resolve(__dirname, '../../mcp/stdio.mjs');

describe('MCP over HTTP (stateless Streamable HTTP)', () => {
  let server: Server;
  let url: string;
  beforeAll(async () => {
    server = createServer(createHttpHandler(fileReader(ROOT)));
    await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
    url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/api/mcp`;
  });
  afterAll(() => new Promise<void>((r) => server.close(() => r())));

  const post = (body: unknown) =>
    fetch(url, { method: 'POST', headers: { 'content-type': 'application/json', accept: 'application/json, text/event-stream' }, body: typeof body === 'string' ? body : JSON.stringify(body) });

  it('answers a request with JSON', async () => {
    const r = await post({ jsonrpc: '2.0', id: 1, method: 'tools/list' });
    expect(r.status).toBe(200);
    expect(r.headers.get('content-type')).toMatch(/application\/json/);
    expect((await r.json()).result.tools.length).toBe(6);
  });

  it('accepts a notification with 202 and no body', async () => {
    const r = await post({ jsonrpc: '2.0', method: 'notifications/initialized' });
    expect(r.status).toBe(202);
    expect(await r.text()).toBe('');
  });

  it('rejects bad JSON, batches and GET', async () => {
    expect((await (await post('{nope')).json()).error.code).toBe(-32700);
    expect((await (await post([{ jsonrpc: '2.0', id: 1, method: 'ping' }])).json()).error.code).toBe(-32600);
    const g = await fetch(url);
    expect(g.status).toBe(405);
    expect(g.headers.get('allow')).toBe('POST');
  });

  it('rejects a body over 64 KiB', async () => {
    const r = await post({ jsonrpc: '2.0', id: 1, method: 'ping', params: { pad: 'x'.repeat(70_000) } });
    expect(r.status).toBe(413);
  });
});

describe('readers', () => {
  it('fileReader never leaves the root', async () => {
    const read = fileReader(ROOT);
    expect((await read('players/index.json')).count).toBeGreaterThan(0);
    await expect(read('../../package.json')).rejects.toThrow();
    await expect(read('/etc/hostname')).rejects.toThrow();
  });

  it('originReader fetches <origin>/data/<release>/<path> and fails on HTTP errors', async () => {
    const seen: string[] = [];
    const fake = async (u: string) => {
      seen.push(u);
      return u.endsWith('missing.json')
        ? new Response('no', { status: 404 })
        : new Response(await readFile(join(ROOT, 'players/index.json')));
    };
    const read = originReader('https://example.test', 'R1', fake as unknown as typeof fetch);
    expect((await read('players/index.json')).count).toBeGreaterThan(0);
    expect(seen[0]).toBe('https://example.test/data/R1/players/index.json');
    await expect(read('missing.json')).rejects.toThrow();
    await expect(read('../x.json')).rejects.toThrow();
  });
});

describe('siteReader follows the release the live site serves', () => {
  const site = () => {
    const state = { id: 'R1', html: null as string | null, status: 200, seen: [] as string[], clock: 0 };
    const fake = async (u: string) => {
      state.seen.push(u);
      return u.endsWith('/')
        ? new Response(state.html ?? `<html><head><meta name="scvia-release" content="${state.id}"></head></html>`, { status: state.status })
        : new Response('{"ok":true}');
    };
    const read = siteReader('https://example.test/SuperCoach-VIA/', fake as unknown as typeof fetch, () => state.clock);
    return { state, read };
  };

  it('reads the release ID from the home page once, then reads that release', async () => {
    const { state, read } = site();
    expect(await read('teams/index.json')).toEqual({ ok: true });
    await read('players/index.json');
    expect(state.seen).toEqual([
      'https://example.test/SuperCoach-VIA/',
      'https://example.test/SuperCoach-VIA/data/R1/teams/index.json',
      'https://example.test/SuperCoach-VIA/data/R1/players/index.json',
    ]);
  });

  it('moves to a new release after five minutes, with no redeploy', async () => {
    const { state, read } = site();
    await read('teams/index.json');
    state.id = 'R2';
    state.clock = 5 * 60_000 - 1;
    await read('teams/index.json');
    expect(state.seen.at(-1)).toContain('/data/R1/');
    state.clock = 5 * 60_000;
    await read('teams/index.json');
    expect(state.seen.at(-1)).toContain('/data/R2/');
  });

  it('fails when the home page is down or names no safe release, and tries again next time', async () => {
    const { state, read } = site();
    state.status = 503;
    await expect(read('teams/index.json')).rejects.toThrow('503');
    state.status = 200;
    state.html = '<meta name="scvia-release" content="../../x">';
    await expect(read('teams/index.json')).rejects.toThrow('release');
    state.html = null;
    expect(await read('teams/index.json')).toEqual({ ok: true });
  });
});

describe('MCP over stdio', () => {
  it('answers newline-delimited JSON-RPC from a release folder', async () => {
    const child = spawn(process.execPath, [STDIO, ROOT], { stdio: ['pipe', 'pipe', 'pipe'] });
    const lines: string[] = [];
    let buf = '';
    const done = new Promise<void>((res) => {
      child.stdout.on('data', (d: Buffer) => {
        buf += d.toString();
        let i;
        while ((i = buf.indexOf('\n')) >= 0) {
          lines.push(buf.slice(0, i));
          buf = buf.slice(i + 1);
          if (lines.length === 2) res();
        }
      });
    });
    child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: {} }) + '\n');
    child.stdin.write(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }) + '\n');
    child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/call', params: { name: 'search_players', arguments: { query: 'demo player a1' } } }) + '\n');
    await done;
    child.kill();
    const [init, search] = lines.map((l) => JSON.parse(l));
    expect(init.result.serverInfo.name).toBe('supercoach-via');
    expect(JSON.parse(search.result.content[0].text).players[0].name).toBe('Demo Player A1');
  });
});
