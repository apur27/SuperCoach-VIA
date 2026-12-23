import { describe, expect, it } from 'vitest';
import { normalizeText, matchesQuery, searchPlayers, disambiguate, passesFilters, suggestPlayers } from '../../src/lib/search';
import type { PlayerIndexEntry } from '../../src/lib/contracts';

const entry = (o: Partial<PlayerIndexEntry>): PlayerIndexEntry => ({
  id: 'legacy:x', key: 'legacy__x', name: 'X', clubs: [], first_season: null, last_season: null, games: 0, active: false, search: '', ...o,
});

describe('search', () => {
  it('normalizes diacritics, case and whitespace', () => {
    expect(normalizeText('  Zoë   ÄRGER ')).toBe('zoe arger');
    expect(normalizeText('Ōkami-Jones')).toBe('okami-jones');
  });
  it('matches substrings across all tokens in any order', () => {
    const e = entry({ name: 'Demo Zoë Ärger', search: 'demo zoe arger demo club c' });
    expect(matchesQuery(e, normalizeText('zoe'))).toBe(true);
    expect(matchesQuery(e, normalizeText('Ärg zo'))).toBe(true);
    expect(matchesQuery(e, normalizeText('club c zoe'))).toBe(true);
    expect(matchesQuery(e, normalizeText('zoe xyz'))).toBe(false);
    expect(matchesQuery(e, '')).toBe(false);
  });
  it('ranks name-prefix matches first and filters', () => {
    const list = [entry({ id: 'a', name: 'Alpha Demo', search: 'alpha demo' }), entry({ id: 'b', name: 'Demo Beta', search: 'demo beta' })];
    expect(searchPlayers(list, 'demo').map((e) => e.id)).toEqual(['b', 'a']);
    expect(searchPlayers(list, 'demo', { active: true })).toEqual([]);
  });
  it('excludes a gap year when exact season membership is present', () => {
    const gapped = entry({ first_season: 2020, last_season: 2022, seasons: [2020, 2022] });
    const legacy = entry({ first_season: 2020, last_season: 2022 });
    expect(passesFilters(gapped, { season: 2021 })).toBe(false);
    expect(passesFilters(gapped, { season: 2022 })).toBe(true);
    expect(passesFilters(legacy, { season: 2021 })).toBe(true);
  });
  it('disambiguates same-name players by clubs and era', () => {
    const a = entry({ id: 'p1', name: 'Demo Same Name', clubs: ['Demo Club A'], first_season: 2020, last_season: 2026 });
    const b = entry({ id: 'p2', name: 'Demo Same Name', clubs: ['Demo Club Old'], first_season: 1990, last_season: 1994 });
    const c = entry({ id: 'p3', name: 'Unique', clubs: ['Demo Club B'], first_season: 2026, last_season: 2026 });
    const labels = disambiguate([a, b, c]);
    expect(labels.get('p1')).toBe('Demo Club A, 2020–2026');
    expect(labels.get('p2')).toBe('Demo Club Old, 1990–1994');
    expect(labels.get('p3')).toBeUndefined();
  });
});

describe('quick suggestions', () => {
  const p = (name: string, active: boolean, last: number, games: number) => ({ id: name, key: `k.${name}`, name, clubs: ['Collingwood'], active, first_season: 1979, last_season: last, games, search: name.toLowerCase(), seasons: [last] }) as unknown as PlayerIndexEntry;
  const list = [p('Josh Daicos', true, 2026, 175), p('Nick Daicos', true, 2026, 118), p('Peter Daicos', false, 1993, 250), p('Daicos Example', false, 1950, 2)];
  it('offers current players first, then the most experienced', () => {
    expect(suggestPlayers(list, 'daicos', 3).map((x) => x.name)).toEqual(['Josh Daicos', 'Nick Daicos', 'Peter Daicos']);
  });
  it('waits for two letters', () => {
    expect(suggestPlayers(list, 'd', 3)).toEqual([]);
    expect(suggestPlayers(list, '  ', 3)).toEqual([]);
  });
});
