/**
 * Compare two games from one player's game log. Pure helpers: the island renders them.
 *
 * Only recorded values are compared. A stat that is not in the log, or blank in one game, is
 * "not recorded" and has no difference. The text is template-only: it states counts, never a
 * role, injury, selection, price or SuperCoach score.
 */
import { isSafeId } from './ids';
import type { GameRow } from './stats';

export interface CompareMetric {
  stat: string;
  label: string;
  /** "%" for time on ground; empty for counts */
  unit: '' | '%';
}

export const COMPARE_METRICS: readonly CompareMetric[] = [
  { stat: 'disposals', label: 'Disposals', unit: '' },
  { stat: 'contested_possessions', label: 'Contested possessions', unit: '' },
  { stat: 'clearances', label: 'Clearances', unit: '' },
  { stat: 'tackles', label: 'Tackles', unit: '' },
  { stat: 'goals', label: 'Goals', unit: '' },
  { stat: 'time_on_ground_pct', label: 'Time on ground', unit: '%' },
];

export interface CompareRow extends CompareMetric {
  a: number | null;
  b: number | null;
  /** b minus a; null when either game has no recorded value */
  diff: number | null;
  diffUnit: '' | 'percentage points';
  /** false when the release has no column for this stat in this season */
  inLog: boolean;
}

export function compareGames(columns: readonly string[], a: GameRow, b: GameRow): CompareRow[] {
  return COMPARE_METRICS.map((m) => {
    const i = columns.indexOf(m.stat);
    const va = i >= 0 ? a.stats[i] ?? null : null;
    const vb = i >= 0 ? b.stats[i] ?? null : null;
    return {
      ...m,
      a: va,
      b: vb,
      diff: va === null || vb === null ? null : Math.round((vb - va) * 10) / 10,
      diffUnit: m.unit === '%' ? 'percentage points' : '',
      inLog: i >= 0,
    };
  });
}

export function signed(n: number): string {
  return n > 0 ? `+${n}` : `${n}`;
}

export interface CompareText {
  fact: string;
  limitation: string;
  followUp: string;
  /** labels of metrics with no recorded value in at least one of the two games */
  missing: string[];
}

function phrase(r: CompareRow): string {
  const label = r.label.toLowerCase();
  if (r.a === r.b && r.unit === '') return `${r.a} ${r.label.toLowerCase()} in both games`;
  const u = r.unit;
  const unit = r.diffUnit ? ` ${r.diffUnit}` : '';
  return `${label} ${r.a}${u} to ${r.b}${u} (${signed(r.diff ?? 0)}${unit})`;
}

export function compareText(columns: readonly string[], a: GameRow, b: GameRow): CompareText {
  const rows = compareGames(columns, a, b);
  const known = rows.filter((r) => r.diff !== null);
  const missing = rows.filter((r) => r.diff === null).map((r) => r.label);
  const parts = known.map(phrase);
  const fact = parts.length
    ? `${parts.join('; ')}.`.replace(/^./, (c) => c.toUpperCase())
    : 'No compared statistic is recorded for both games.';
  const hasCba = columns.includes('centre_attendances');
  const limitation = `These are counts from two games. More clearances alone cannot prove a midfield role${hasCba ? '' : ', and centre-bounce attendances are not in this release'}. SuperCoach scores are not in this release.`;
  const counts = known.filter((r) => r.unit === '' && r.diff !== 0);
  const biggest = counts.sort((x, y) => Math.abs(y.diff ?? 0) - Math.abs(x.diff ?? 0))[0];
  const followUp = biggest
    ? `Did the change in ${biggest.label.toLowerCase()} continue in the games after ${b.match_date ?? 'the later game'}?`
    : 'Do later games show any change from this pattern?';
  return { fact, limitation, followUp, missing };
}

const SEP = '~';

export function formatCompareParam(a: string, b: string): string {
  return `${a}${SEP}${b}`;
}

/** Two different safe match ids, or null. */
export function parseCompareParam(raw: string | null | undefined): [string, string] | null {
  if (!raw) return null;
  const parts = raw.split(SEP);
  if (parts.length !== 2) return null;
  const [a, b] = parts as [string, string];
  if (!isSafeId(a) || !isSafeId(b) || a === b) return null;
  return [a, b];
}
