/**
 * What a player did, from recorded games only. These are counts of past games, not forecasts.
 * A game without a record is left out of every count; it is never read as zero.
 */
import type { PlayerDetail } from './contracts';

const recorded = (values: readonly (number | null)[]) => values.filter((v): v is number => v !== null);
const average = (values: readonly number[]) => values.reduce((a, b) => a + b, 0) / values.length;

export interface FormSummary { games: number; mean: number; last5: number | null; low: number; high: number; inside: number }

/** The usual range drops the lowest and highest tenth of games, then counts the games inside it. */
export function formSummary(values: readonly (number | null)[]): FormSummary | null {
  const v = recorded(values);
  if (!v.length) return null;
  const sorted = [...v].sort((a, b) => a - b);
  const cut = Math.floor(v.length / 10);
  const low = sorted[cut]!;
  const high = sorted[v.length - 1 - cut]!;
  return { games: v.length, mean: average(v), last5: v.length >= 5 ? average(v.slice(-5)) : null, low, high, inside: v.filter((x) => x >= low && x <= high).length };
}

export interface HitRate { line: number; hits: number; games: number }

/** How often each line was reached. Keeps the lines that say most: always reached once, then the closest to even. */
export function hitRates(values: readonly (number | null)[]): HitRate[] {
  const v = recorded(values);
  const max = Math.max(0, ...v);
  const step = max >= 20 ? 5 : max >= 10 ? 2 : 1;
  const all: HitRate[] = [];
  for (let line = step; line <= max; line += step) all.push({ line, hits: v.filter((x) => x >= line).length, games: v.length });
  const always = all.filter((h) => h.hits === h.games).slice(-1);
  const sometimes = all.filter((h) => h.hits < h.games).sort((a, b) => Math.abs(a.hits / a.games - 0.5) - Math.abs(b.hits / b.games - 0.5));
  return [...always, ...sometimes.slice(0, 5 - always.length)].sort((a, b) => a.line - b.line);
}

export interface BoardRow { id: string; name: string; club: string; games: number; mean: number }

/** Season leaders by average. Players need half the games of the busiest player, so finals do not decide the list. */
export function seasonBoard(players: readonly PlayerDetail[], season: number, stat: string, top: number): { minGames: number; rows: BoardRow[] } {
  const lines = players.flatMap((p) => {
    const s = p.seasons.find((x) => x.season === season);
    return s ? [{ p, s }] : [];
  });
  const minGames = Math.ceil(Math.max(0, ...lines.map(({ s }) => s.games)) / 2);
  const rows = lines.flatMap(({ p, s }) => {
    const i = p.stat_names.indexOf(stat);
    const total = i < 0 ? null : s.stats.total[i] ?? null;
    const games = i < 0 ? 0 : s.stats.observed_games[i] ?? 0;
    if (total === null || games === 0 || games < minGames) return [];
    const club = s.clubs.map((id) => p.clubs.find((c) => c.club_id === id)?.name ?? id).join(', ');
    return [{ id: p.id, name: p.name, club, games, mean: total / games }];
  });
  return { minGames, rows: rows.sort((a, b) => b.mean - a.mean || a.name.localeCompare(b.name)).slice(0, top) };
}
