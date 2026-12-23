import { describe, expect, it } from 'vitest';
import { averageOnly, byStatOrder, lowerIsBetter, statLabel } from '../../src/lib/stat-label';

describe('statistic names a reader sees', () => {
  it('uses football wording and never shows a raw key', () => {
    expect(statLabel('time_on_ground_pct')).toBe('Time on ground %');
    expect(statLabel('one_percenters')).toBe('One-percenters');
    expect(statLabel('inside_50s')).toBe('Inside 50s');
    expect(statLabel('contested_possessions')).toBe('Contested possessions');
    expect(statLabel('some_new_stat')).toBe('Some new stat');
  });
  it('lists the statistics fans look for first; unknown keys keep their order at the end', () => {
    const keys = ['behinds', 'zeta', 'time_on_ground_pct', 'goals', 'alpha', 'disposals'];
    expect(byStatOrder(keys, (k) => k)).toEqual(['disposals', 'goals', 'behinds', 'time_on_ground_pct', 'zeta', 'alpha']);
    expect(keys[0]).toBe('behinds'); // the input is not changed
  });
  it('knows a percentage cannot be summed and that fewer clangers is better', () => {
    expect(averageOnly('time_on_ground_pct')).toBe(true);
    expect(averageOnly('disposals')).toBe(false);
    expect(lowerIsBetter('clangers')).toBe(true);
    expect(lowerIsBetter('frees_against')).toBe(true);
    expect(lowerIsBetter('marks')).toBe(false);
  });
});
