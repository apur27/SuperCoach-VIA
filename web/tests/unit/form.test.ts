import { describe, expect, it } from 'vitest';
import { formSummary, hitRates, seasonBoard } from '../../src/lib/form';
import type { PlayerDetail } from '../../src/lib/contracts';

const GAMES = [41, 33, 36, 31, 39, 42, 34, 29, 28, 34, 37, 35, 41, 37, 31, 28, 36, 39, 35, 39, 36, 26, 30]; // Nick Daicos, 2026

describe('what a player did in a season', () => {
  it('states a range with the number of games that were really inside it', () => {
    const s = formSummary(GAMES)!;
    expect(s.games).toBe(23);
    expect(s.mean).toBeCloseTo(797 / 23, 10);
    expect([s.low, s.high]).toEqual([28, 41]);
    expect(s.inside).toBe(GAMES.filter((v) => v >= 28 && v <= 41).length);
    expect(s.last5).toBeCloseTo((35 + 39 + 36 + 26 + 30) / 5, 10);
  });
  it('leaves games without a record out of every count and never reads them as zero', () => {
    const s = formSummary([10, null, 20])!;
    expect(s).toMatchObject({ games: 2, mean: 15, last5: null });
    expect(hitRates([10, null, 20]).every((h) => h.games === 2)).toBe(true);
    expect(formSummary([null, null])).toBeNull();
    expect(hitRates([])).toEqual([]);
  });
  it('counts how often a line was reached, in rising order', () => {
    const h = hitRates(GAMES);
    expect(h.map((x) => x.line)).toEqual([25, 30, 35, 40]);
    expect(h.find((x) => x.line === 30)).toEqual({ line: 30, hits: GAMES.filter((v) => v >= 30).length, games: 23 });
    expect(h.length).toBeLessThanOrEqual(5);
  });
  it('uses steps of one for low-count statistics', () => {
    expect(hitRates([0, 1, 0, 3, 2, 1]).map((x) => x.line)).toEqual([1, 2, 3]);
    expect(hitRates([0, 0, 0])).toEqual([]);
  });
});

const player = (id: string, games: number, disposals: number, observed = games): PlayerDetail => ({
  id, key: `k.${id}`, name: id, clubs: [{ club_id: 'a', name: 'Club A' }], stat_names: ['disposals'],
  seasons: [{ season: 2026, games, clubs: ['a'], games_resource: 'x', stats: { total: [disposals], observed_games: [observed], eligible_games: [games] } }],
} as unknown as PlayerDetail);

describe('season leaders by average', () => {
  it('ranks on the average, so extra finals games do not lift a player', () => {
    const b = seasonBoard([player('finalist', 27, 27 * 28), player('best', 22, 22 * 35), player('cameo', 2, 90)], 2026, 'disposals', 5);
    expect(b.minGames).toBe(14); // half of the most games played by anyone
    expect(b.rows.map((r) => r.id)).toEqual(['best', 'finalist']);
    expect(b.rows[0]).toMatchObject({ mean: 35, games: 22, club: 'Club A' });
  });
  it('divides by games with a record and skips players without the season or statistic', () => {
    const b = seasonBoard([player('gaps', 20, 300, 15)], 2026, 'disposals', 5);
    expect(b.rows[0]).toMatchObject({ mean: 20, games: 15 });
    expect(seasonBoard([player('p', 20, 300)], 2025, 'disposals', 5).rows).toEqual([]);
    expect(seasonBoard([player('p', 20, 300)], 2026, 'marks', 5).rows).toEqual([]);
  });
});
