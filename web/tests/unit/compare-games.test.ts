import { describe, expect, it } from 'vitest';
import { compareGames, compareText, parseCompareParam, formatCompareParam, COMPARE_METRICS } from '../../src/lib/compare-games';
import type { GameRow } from '../../src/lib/stats';

const COLS = ['disposals', 'kicks', 'contested_possessions', 'clearances', 'tackles', 'goals', 'time_on_ground_pct'];

function row(id: string, date: string, opp: string, stats: (number | null)[]): GameRow {
  return { match_id: id, match_date: date, date_quality: 'source', stage_label: '1', club_id: 'demo_a', opponent_club_id: opp.toLowerCase(), opponent_name: opp, result: 'W', career_game_counter: null, stats };
}

// Synthetic values in the shape of the acceptance case (same disposals; contested work and clearances up).
const A = row('m:2026:r01:x', '2026-03-08', 'Demo B', [41, 20, 6, 4, 3, 1, 85]);
const B = row('m:2026:r16:y', '2026-06-20', 'Demo C', [41, 22, 14, 9, 5, 0, 90]);

describe('compareGames', () => {
  it('gives the difference per metric, B minus A, in the fixed order', () => {
    const c = compareGames(COLS, A, B);
    expect(c.map((m) => m.stat)).toEqual(COMPARE_METRICS.map((m) => m.stat));
    const by = Object.fromEntries(c.map((m) => [m.stat, m]));
    expect(by.disposals).toMatchObject({ a: 41, b: 41, diff: 0 });
    expect(by.contested_possessions).toMatchObject({ a: 6, b: 14, diff: 8 });
    expect(by.clearances).toMatchObject({ a: 4, b: 9, diff: 5 });
    expect(by.time_on_ground_pct).toMatchObject({ a: 85, b: 90, diff: 5, diffUnit: 'percentage points' });
  });

  it('marks a stat that is not in the log, or blank in one game, as not recorded (never zero)', () => {
    const cols = ['disposals', 'goals'];
    const c = compareGames(cols, row('a', '1990-04-01', 'X', [20, null]), row('b', '1990-04-08', 'Y', [25, 2]));
    const by = Object.fromEntries(c.map((m) => [m.stat, m]));
    expect(by.goals).toMatchObject({ a: null, b: 2, diff: null });
    expect(by.clearances).toMatchObject({ a: null, b: null, diff: null, inLog: false });
    expect(by.disposals?.diff).toBe(5);
  });
});

describe('compareText', () => {
  it('states one short factual comparison, one limitation and one follow-up question', () => {
    const t = compareText(COLS, A, B);
    expect(t.fact).toContain('41 disposals in both games');
    expect(t.fact).toContain('contested possessions 6 to 14 (+8)');
    expect(t.fact).toContain('time on ground 85% to 90% (+5 percentage points)');
    expect(t.limitation).toMatch(/cannot prove a midfield role/);
    expect(t.limitation).toMatch(/centre-bounce attendances are not in this release/i);
    expect(t.followUp).toMatch(/\?$/);
    expect(t.followUp).toContain('contested possessions');
    for (const s of [t.fact, t.limitation, t.followUp]) {
      expect(s).not.toMatch(/injur|role is|captain|price|selected/i);
    }
  });

  it('says what is missing instead of comparing it', () => {
    const t = compareText(['disposals'], row('a', '1950-04-01', 'X', [12]), row('b', '1950-04-08', 'Y', [15]));
    expect(t.fact).toContain('Disposals 12 to 15 (+3)');
    expect(t.missing).toEqual(['Contested possessions', 'Clearances', 'Tackles', 'Goals', 'Time on ground']);
  });
});

describe('compare URL parameter', () => {
  it('round-trips two match ids and rejects anything else', () => {
    const v = formatCompareParam('m:2026:r01:x', 'm:2026:r16:y');
    expect(parseCompareParam(v)).toEqual(['m:2026:r01:x', 'm:2026:r16:y']);
    expect(parseCompareParam(null)).toBeNull();
    expect(parseCompareParam('one-only')).toBeNull();
    expect(parseCompareParam('a~a')).toBeNull();
    expect(parseCompareParam('<script>~x')).toBeNull();
  });
});
