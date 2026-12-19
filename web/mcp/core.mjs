// Read-only MCP server over a sealed release's public JSON (the same files the site serves).
// Transport-free: handle(message) takes one JSON-RPC message and returns the response,
// or null for a notification. readJson(path) reads a path relative to the release root.

const SERVER = { name: 'supercoach-via', version: '1.0.0' };
const DEFAULT_PROTOCOL = '2025-06-18';
const KEY = /^k\.[A-Za-z0-9_-]{1,200}$/;
const MAX_LIMIT = 50;

class ToolError extends Error {}

const fold = (s) => String(s).normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().trim();
const needKey = (v) => {
  if (typeof v !== 'string' || !KEY.test(v)) throw new ToolError('player_key must be a key from search_players, like k.bGVn...');
  return v;
};
const needSeason = (v) => {
  const n = typeof v === 'string' && /^\d{4}$/.test(v) ? Number(v) : v;
  if (!Number.isInteger(n) || n < 1858 || n > 2100) throw new ToolError('season must be a four-digit year');
  return n;
};
const read = async (readJson, path, what) => {
  try {
    return await readJson(path);
  } catch {
    throw new ToolError(`${what} is not in this release`);
  }
};

const named = (names, values) => Object.fromEntries(names.map((n, i) => [n, values?.[i] ?? null]));

const TOOLS = [
  {
    name: 'search_players',
    description: 'Find AFL players by name or club (case and accent free). Returns player_key values for the other tools.',
    inputSchema: {
      type: 'object',
      properties: { query: { type: 'string', minLength: 2 }, limit: { type: 'integer', minimum: 1, maximum: MAX_LIMIT } },
      required: ['query'],
    },
    async run(readJson, { query, limit = 10 }) {
      if (typeof query !== 'string' || fold(query).length < 2) throw new ToolError('query needs at least 2 letters');
      const n = Math.min(Math.max(1, Number(limit) || 10), MAX_LIMIT);
      const words = fold(query).split(/\s+/);
      const idx = await read(readJson, 'players/index.json', 'The player index');
      const hits = idx.players.filter((p) => {
        const hay = fold(p.search ?? p.name);
        return words.every((w) => hay.includes(w));
      });
      hits.sort((a, b) => Number(b.active) - Number(a.active) || b.games - a.games);
      return {
        total: hits.length,
        players: hits.slice(0, n).map(({ key, name, clubs, games, first_season, last_season, active }) => ({
          player_key: key, name, clubs, games, first_season, last_season, active,
        })),
      };
    },
  },
  {
    name: 'get_player',
    description: 'One player: profile, career totals (observed games only; a blank cell is not zero) and a per-season summary.',
    inputSchema: { type: 'object', properties: { player_key: { type: 'string' } }, required: ['player_key'] },
    async run(readJson, args) {
      const key = needKey(args.player_key);
      const p = await read(readJson, `players/${key}.json`, 'This player');
      return {
        player_key: key,
        name: p.name,
        birth_date: p.birth_date,
        debut_date: p.debut_date,
        height_cm: p.height_cm,
        weight_kg: p.weight_kg,
        clubs: (p.clubs ?? []).map((c) => c.name),
        career_games: p.career_games,
        career_totals: named(p.stat_names, p.career?.total),
        career_observed_games: named(p.stat_names, p.career?.observed_games),
        seasons: (p.seasons ?? []).map((s) => ({
          season: s.season,
          games: s.games,
          clubs: s.clubs,
          totals: named(p.stat_names, s.stats?.total),
        })),
        coverage_note: p.coverage_note,
      };
    },
  },
  {
    name: 'get_player_games',
    description: 'Every game a player played in one season, with date, round, opponent, result, score and named stats (null = not recorded).',
    inputSchema: {
      type: 'object',
      properties: { player_key: { type: 'string' }, season: { type: 'integer' } },
      required: ['player_key', 'season'],
    },
    async run(readJson, args) {
      const key = needKey(args.player_key);
      const season = needSeason(args.season);
      const p = await read(readJson, `players/${key}.json`, 'This player');
      const s = (p.seasons ?? []).find((x) => x.season === season);
      if (!s?.games_resource) throw new ToolError(`${p.name} has no games in ${season}`);
      const log = await read(readJson, s.games_resource, 'This season log');
      const matches = await readJson(`matches/${season}/index.json`).catch(() => ({ matches: [] }));
      const byId = new Map(matches.matches.map((m) => [m.match_id, m]));
      const g = log.games;
      const games = g.match_id.map((id, i) => {
        const m = byId.get(id);
        const club = g.club_id[i];
        const mine = m && (m.home.club_id === club ? m.home : m.away);
        const theirs = m && (m.home.club_id === club ? m.away : m.home);
        return {
          match_id: id,
          match_date: m?.match_date ?? g.match_date?.[i] ?? null,
          round: m?.stage_label ?? g.stage_label?.[i] ?? null,
          venue: m?.venue ?? null,
          club_id: club,
          opponent: theirs?.name ?? g.opponent_name?.[i] ?? null,
          result: g.result?.[i] ?? null,
          score: mine && theirs ? `${mine.score}-${theirs.score}` : null,
          career_game: g.career_game_counter?.[i] ?? null,
          stats: named(log.stat_columns, g.stats[i]),
        };
      });
      return { player_key: key, name: p.name, season, games };
    },
  },
  {
    name: 'list_teams',
    description: 'All clubs with their club_id, active flag and first and last season.',
    inputSchema: { type: 'object', properties: {} },
    async run(readJson) {
      const t = await read(readJson, 'teams/index.json', 'The team index');
      return { teams: t.teams.map(({ club_id, name, active, first_season, last_season }) => ({ club_id, name, active, first_season, last_season })) };
    },
  },
  {
    name: 'get_season_matches',
    description: 'Every match in one season: date, round, venue, teams, goals, behinds, score and winner.',
    inputSchema: { type: 'object', properties: { season: { type: 'integer' } }, required: ['season'] },
    async run(readJson, args) {
      const season = needSeason(args.season);
      return read(readJson, `matches/${season}/index.json`, `Season ${season}`);
    },
  },
  {
    name: 'get_season_lab',
    description: 'Season Lab for the release season: ladder, finals and premiership odds, team ratings, player form and their limits.',
    inputSchema: { type: 'object', properties: {} },
    async run(readJson) {
      return read(readJson, 'lab/index.json', 'Season Lab');
    },
  },
];
const BY_NAME = new Map(TOOLS.map((t) => [t.name, t]));

export function createMcp(readJson) {
  const ok = (id, result) => ({ jsonrpc: '2.0', id, result });
  const fail = (id, code, message) => ({ jsonrpc: '2.0', id: id ?? null, error: { code, message } });

  async function handle(msg) {
    if (!msg || typeof msg !== 'object' || msg.jsonrpc !== '2.0' || typeof msg.method !== 'string') {
      return fail(msg?.id, -32600, 'Invalid Request');
    }
    const { id, method, params = {} } = msg;
    if (id === undefined) return null; // notification
    switch (method) {
      case 'initialize':
        return ok(id, {
          protocolVersion: typeof params.protocolVersion === 'string' ? params.protocolVersion : DEFAULT_PROTOCOL,
          capabilities: { tools: { listChanged: false } },
          serverInfo: SERVER,
          instructions: 'Read-only AFL data from the SuperCoach VIA release. Find a player_key with search_players first.',
        });
      case 'ping':
        return ok(id, {});
      case 'tools/list':
        return ok(id, { tools: TOOLS.map(({ name, description, inputSchema }) => ({ name, description, inputSchema })) });
      case 'tools/call': {
        const tool = BY_NAME.get(params.name);
        if (!tool) return fail(id, -32602, `Unknown tool: ${params.name}`);
        try {
          const out = await tool.run(readJson, params.arguments ?? {});
          return ok(id, { content: [{ type: 'text', text: JSON.stringify(out) }] });
        } catch (e) {
          const text = e instanceof ToolError ? e.message : 'The tool failed to read the release';
          return ok(id, { content: [{ type: 'text', text }], isError: true });
        }
      }
      default:
        return fail(id, -32601, `Method not found: ${method}`);
    }
  }
  return { handle };
}
