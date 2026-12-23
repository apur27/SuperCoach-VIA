/**
 * One watchlist card: latest change, selection state and next match, from the release only.
 * Never infers an omission, injury or deadline: absent data is stated as absent.
 */
import type { PlayerDetail } from './contracts';
import { stageText } from './matches';
import { expandStats } from './stats';

export interface WatchSummary {
  /** latest club and season, plus birth year: tells same-name players apart */
  context: string | null;
  latest: string;
  selection: string;
  next: { match_id: string; text: string; when: { iso: string | null; local: string | null } } | null;
}

const one = (n: number) => n.toFixed(1);

export function watchSummary(p: PlayerDetail): WatchSummary {
  const lines = [...p.seasons].sort((a, b) => b.season - a.season);
  const line = lines[0];
  const meanOf = (l: (typeof lines)[number] | undefined) =>
    l ? expandStats(p.stat_names, l.stats, l.games).find((s) => s.stat === 'disposals')?.mean ?? null : null;
  const mean = meanOf(line);
  const prev = lines[1];
  const prevMean = meanOf(prev);
  const f = p.forecast;
  let latest: string;
  if (!line) latest = 'No games recorded.';
  else if (f && f.recent_mean_5 !== null && mean !== null) {
    const d = f.recent_mean_5 - mean;
    latest = `Last 5 games: ${one(f.recent_mean_5)} disposals per game (${line.season} season: ${one(mean)}, ${d >= 0 ? '+' : ''}${one(d)}).`;
  } else if (mean !== null && prev && prevMean !== null) {
    const d = mean - prevMean;
    latest = `${line.season} season: ${one(mean)} disposals per game over ${line.games} games (${prev.season}: ${one(prevMean)}, ${d >= 0 ? '+' : ''}${one(d)}).`;
  } else if (mean !== null) latest = `${line.season} season: ${one(mean)} disposals per game over ${line.games} games.`;
  else latest = `${line.season} season: ${line.games} games; disposals not recorded.`;
  const selection = !f ? 'No team list in this release' : f.selection_status === 'confirmed' ? 'Named in the team list' : 'Selection not confirmed';
  const next = f
    ? { match_id: f.match_id, text: `v ${f.opponent_name ?? 'opponent not recorded'}, ${stageText(f.stage_label)} ${f.season}`, when: { iso: f.scheduled_at, local: f.scheduled_local } }
    : null;
  const born = p.birth_date ? ` · born ${p.birth_date.slice(0, 4)}` : '';
  const clubName = new Map(p.clubs.map((c) => [c.club_id, c.name]));
  const context = line ? `${line.clubs.map((c) => clubName.get(c) ?? c).join(', ')}, ${line.season}${born}` : null;
  return { context, latest, selection, next };
}
