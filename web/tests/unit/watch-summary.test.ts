import { describe, expect, it } from 'vitest';
import { watchSummary } from '../../src/lib/watch-summary';
import type { PlayerDetail, PredictionRow } from '../../src/lib/contracts';

const cols = (total: number | null, observed: number) => ({ total: [total], observed_games: [observed], eligible_games: [observed] });
function player(forecast: Partial<PredictionRow> | null, seasons = [{ season: 2026, games: 10, clubs: ['demo_west'], stats: cols(250, 10) }, { season: 2025, games: 20, clubs: ['demo_west'], stats: cols(400, 20) }]): PlayerDetail {
  return {
    id: 'legacy:x', name: 'Demo X', stat_names: ['disposals'], seasons, clubs: [{ club_id: 'demo_west', name: 'Demo West' }],
    forecast: forecast === null ? null : ({ predicted_disposals: 24.6, recent_mean_5: 27.2, selection_status: 'unconfirmed', opponent_name: 'Demo B', stage_label: '5', season: 2026, scheduled_at: null, scheduled_local: '2026-10-03 19:30', match_id: 'demo:2026:r05:a-b', ...forecast } as PredictionRow),
  } as unknown as PlayerDetail;
}

describe('watchSummary', () => {
  it('states the latest change from recorded means only', () => {
    const s = watchSummary(player({}));
    expect(s.latest).toBe('Last 5 games: 27.2 disposals per game (2026 season: 25.0, +2.2).');
  });
  it('without a recent mean it compares the latest season with the one before', () => {
    expect(watchSummary(player(null)).latest).toBe('2026 season: 25.0 disposals per game over 10 games (2025: 20.0, +5.0).');
    expect(watchSummary(player(null, [{ season: 2026, games: 3, clubs: ['demo_west'], stats: cols(60, 3) }] as never)).latest)
      .toBe('2026 season: 20.0 disposals per game over 3 games.');
  });
  it('names the latest club and birth year so same-name players can be told apart', () => {
    const p = { ...player(null), birth_date: '2000-04-17' } as PlayerDetail;
    expect(watchSummary(p).context).toBe('Demo West, 2026 · born 2000');
    expect(watchSummary({ ...p, birth_date: null } as PlayerDetail).context).toBe('Demo West, 2026');
  });
  it('never infers an omission: no team list is not "omitted"', () => {
    expect(watchSummary(player(null)).selection).toBe('No team list in this release');
    expect(watchSummary(player({ selection_status: 'unconfirmed' })).selection).toBe('Selection not confirmed');
    expect(watchSummary(player({ selection_status: 'confirmed' })).selection).toBe('Named in the team list');
    for (const f of [null, {}, { selection_status: 'confirmed' as const }]) {
      expect(watchSummary(player(f)).selection).not.toMatch(/omit|dropped|injur|out\b/i);
    }
  });
  it('gives the next relevant match only when the release has one', () => {
    expect(watchSummary(player({})).next).toEqual({ match_id: 'demo:2026:r05:a-b', text: 'v Demo B, Round 5 2026', when: { iso: null, local: '2026-10-03 19:30' } });
    expect(watchSummary(player(null)).next).toBeNull();
  });
  it('handles a player with no seasons', () => {
    expect(watchSummary(player(null, [])).latest).toBe('No games recorded.');
  });
});
