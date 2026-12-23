import { describe, expect, it } from 'vitest';
import { seasonReview, statusLabel, teamScoreText, resultLine, reasonText, isReplay, stageText, matchTitle, plainNote } from '../../src/lib/matches';
import type { MatchSummary } from '../../src/lib/contracts';

const team = (club_id: string, goals: number | null, behinds: number | null) => ({ club_id, name: club_id, goals, behinds, score: goals === null || behinds === null ? null : goals * 6 + behinds });
const m = (o: Partial<MatchSummary>): MatchSummary => ({
  match_id: 'x', season: 2026, stage_id: 'r01', stage_label: 'Round 1', stage_type: 'regular', round_number: 1, stage_order: 1, replay_occurrence: 1,
  local_start: null, match_date: null, date_precision: 'unknown', status: 'complete', venue: null, home: team('a', 1, 1), away: team('b', 0, 0), winner_club_id: 'a', ...o,
});

describe('match display', () => {
  it('distinguishes a zero score from a missing score', () => {
    expect(teamScoreText(team('a', 0, 0))).toBe('0.0 (0)');
    expect(teamScoreText(team('a', null, null))).toBe('score not recorded');
  });
  it('labels statuses honestly', () => {
    expect(statusLabel('postponed')).toBe('Postponed');
    expect(statusLabel('unknown')).toBe('Status unknown');
    expect(statusLabel('scheduled')).toBe('Scheduled');
  });
  it('describes results including draws and missing scores', () => {
    expect(resultLine(m({}))).toBe('a won by 7');
    expect(resultLine(m({ home: team('a', 1, 1), away: team('b', 1, 1), winner_club_id: null }))).toBe('Draw');
    expect(resultLine(m({ status: 'unknown', home: team('a', null, null), away: team('b', null, null), winner_club_id: null }))).toBe('Result not recorded');
    expect(resultLine(m({ status: 'scheduled', winner_club_id: null }))).toBe('Not yet played');
    expect(resultLine(m({ status: 'postponed', winner_club_id: null }))).toBe('Postponed');
  });
  it('flags replays', () => {
    expect(isReplay(m({ replay_occurrence: 2 }))).toBe(true);
    expect(isReplay(m({}))).toBe(false);
  });
  it('explains forecast unavailability', () => {
    expect(reasonText('no_valid_future_fixture')).toMatch(/No valid future fixture/);
    expect(reasonText(null)).toBe('No reason was recorded.');
    expect(reasonText('custom reason text')).toBe('custom reason text');
  });
  it('titles a regular round "Round N" and keeps a final\'s name (O55-08)', () => {
    expect(stageText('17', 'regular')).toBe('Round 17');
    expect(stageText('Grand Final', 'final')).toBe('Grand Final');
    expect(stageText('Opening Round', 'regular')).toBe('Opening Round');
    const s = m({ stage_label: '17', stage_type: 'regular', home: team('Collingwood', 1, 1), away: team('Richmond', 0, 0) });
    expect(matchTitle(s)).toBe('Collingwood v Richmond, Round 17 2026');
    expect(matchTitle(m({ stage_label: 'Grand Final', stage_type: 'final' }))).toBe('a v b, Grand Final 2026');
  });
});

describe('seasonReview', () => {
  it('shows a completed season from a decided Grand Final when nothing is scheduled', () => {
    const gf = m({ match_id: 'gf', stage_id: 'gf', stage_label: 'Grand Final', stage_type: 'final', match_date: '2026-09-26', home: team('Fremantle', 13, 11), away: team('Brisbane Lions', 14, 12), winner_club_id: 'Brisbane Lions' });
    const r = seasonReview([gf, m({ match_id: 'pf', stage_id: 'pf', stage_type: 'final' })], []);
    expect(r).toEqual({ kind: 'complete', match: gf, winner: 'Brisbane Lions', loser: 'Fremantle' });
  });
  it('is not complete while games are still scheduled, or when the Grand Final is drawn', () => {
    const gf = m({ stage_id: 'gf', stage_type: 'final', winner_club_id: 'a' });
    expect(seasonReview([gf], [m({ status: 'scheduled' })])?.kind).toBe('latest');
    expect(seasonReview([m({ stage_id: 'gf', stage_type: 'final', winner_club_id: null })], [])?.kind).toBe('latest');
  });
  it('gives the latest result, or nothing for an empty release', () => {
    const r1 = m({ match_id: 'r1' });
    expect(seasonReview([r1], [])).toEqual({ kind: 'latest', match: r1 });
    expect(seasonReview([], [])).toBeNull();
  });
});

describe('release notes in plain words', () => {
  it('replaces machine reasons with their explanation', () => {
    expect(plainNote('No current forecast: unavailable (no_valid_future_fixture).')).toBe('No current forecast: no future matches are scheduled yet.');
    expect(plainNote('legacy_unknown archive: imported legacy forecast CSVs')).toBe('Legacy archive: imported legacy forecast CSVs');
    expect(plainNote('Imported from legacy CSV files.')).toBe('Imported from legacy CSV files.');
  });
});
