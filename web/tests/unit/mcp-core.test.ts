import { readFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { createMcp } from '../../mcp/core.mjs';

const ROOT = resolve(__dirname, '../fixtures/demo-release');
const readJson = async (path: string) => JSON.parse(await readFile(join(ROOT, path), 'utf8'));
const A1 = 'k.bGVnYWN5OmRlbW9fcGxheWVyX2Ex';

type Rpc = {
  jsonrpc: string;
  id: unknown;
  result: { isError?: boolean; content: { text: string }[]; tools: { name: string; inputSchema: { type: string } }[]; protocolVersion: string; capabilities: { tools?: object }; serverInfo: { name: string } };
  error?: { code: number; message: string };
};
const mcp = createMcp(readJson);
const call = (name: string, args: Record<string, unknown>) =>
  mcp.handle({ jsonrpc: '2.0', id: 9, method: 'tools/call', params: { name, arguments: args } }) as Promise<Rpc>;
const payload = (r: Rpc) => JSON.parse(r.result.content[0]!.text);

describe('MCP core', () => {
  it('initializes with the tools capability and echoes the protocol version', async () => {
    const r = (await mcp.handle({
      jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18', capabilities: {} },
    })) as Rpc;
    expect(r.id).toBe(1);
    expect(r.result.protocolVersion).toBe('2025-06-18');
    expect(r.result.capabilities.tools).toBeDefined();
    expect(r.result.serverInfo.name).toBe('supercoach-via');
  });

  it('returns no response for a notification', async () => {
    expect(await mcp.handle({ jsonrpc: '2.0', method: 'notifications/initialized' })).toBeNull();
  });

  it('lists read-only tools with input schemas', async () => {
    const r = (await mcp.handle({ jsonrpc: '2.0', id: 2, method: 'tools/list' })) as Rpc;
    const names = r.result.tools.map((t: { name: string }) => t.name);
    expect(names).toEqual(['search_players', 'get_player', 'get_player_games', 'list_teams', 'get_season_matches', 'get_season_lab']);
    for (const t of r.result.tools) expect(t.inputSchema.type).toBe('object');
  });

  it('searches players by name, case and accent free', async () => {
    const out = payload(await call('search_players', { query: 'zoe arger' }));
    expect(out.players.map((p: { name: string }) => p.name)).toEqual(['Demo Zoë Ärger']);
    const many = payload(await call('search_players', { query: 'demo', limit: 3 }));
    expect(many.players).toHaveLength(3);
    expect(many.total).toBeGreaterThan(3);
  });

  it('gets a player with named career totals and seasons', async () => {
    const out = payload(await call('get_player', { player_key: A1 }));
    expect(out.name).toBe('Demo Player A1');
    expect(out.seasons.map((s: { season: number }) => s.season)).toEqual([2025, 2026]);
    expect(Object.keys(out.career_totals)).toContain('disposals');
  });

  it('gets a season of games joined to opponent, date and score', async () => {
    const out = payload(await call('get_player_games', { player_key: A1, season: 2026 }));
    expect(out.games).toHaveLength(4);
    const g = out.games[0];
    expect(g.match_id).toMatch(/:2026:/);
    expect(g.opponent).toBeTruthy();
    expect(g.match_date).toMatch(/^2026-/);
    expect(typeof g.stats.disposals === 'number' || g.stats.disposals === null).toBe(true);
  });

  it('reports a season the player did not play as a tool error', async () => {
    const r = await call('get_player_games', { player_key: A1, season: 1994 });
    expect(r.result.isError).toBe(true);
  });

  it('rejects unsafe keys and seasons before any read', async () => {
    let reads = 0;
    const guarded = createMcp(async (p: string) => { reads += 1; return readJson(p); });
    const bad = await guarded.handle({ jsonrpc: '2.0', id: 3, method: 'tools/call',
      params: { name: 'get_player', arguments: { player_key: '../release' } } }) as Rpc;
    expect(bad.result.isError).toBe(true);
    const badSeason = await guarded.handle({ jsonrpc: '2.0', id: 4, method: 'tools/call',
      params: { name: 'get_season_matches', arguments: { season: '2026/../x' } } }) as Rpc;
    expect(badSeason.result.isError).toBe(true);
    expect(reads).toBe(0);
  });

  it('lists season matches and teams', async () => {
    const m = payload(await call('get_season_matches', { season: 2026 }));
    expect(m.matches.length).toBeGreaterThan(0);
    expect(m.matches[0].home.name).toBeTruthy();
    const t = payload(await call('list_teams', {}));
    expect(t.teams.length).toBeGreaterThan(0);
  });

  it('says when the release has no Season Lab', async () => {
    const r = await call('get_season_lab', {});
    expect(r.result.isError).toBe(true);
    expect(r.result.content[0]!.text).toMatch(/Season Lab/);
  });

  it('answers unknown methods and tools with JSON-RPC errors', async () => {
    const r = (await mcp.handle({ jsonrpc: '2.0', id: 5, method: 'nope' })) as Rpc;
    expect(r.error?.code).toBe(-32601);
    const t = (await call('nope', {})) as Rpc;
    expect(t.error?.code).toBe(-32602);
  });
});
