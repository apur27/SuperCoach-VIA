/** Display names stay separate from the release keys used to read values. */
const NAMES: Record<string, string> = { time_on_ground_pct: 'Time on ground %', one_percenters: 'One-percenters' };
export function statLabel(key: string): string {
  const words = NAMES[key] ?? key.replaceAll('_', ' ');
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/** What fans look for first. Keys that are not listed follow in their release order. */
const ORDER = [
  'disposals', 'kicks', 'handballs', 'marks', 'tackles', 'goals', 'behinds', 'goal_assists', 'clearances', 'inside_50s', 'hitouts',
  'contested_possessions', 'contested_marks', 'marks_inside_50', 'rebound_50s', 'one_percenters', 'clangers', 'frees_for',
  'frees_against', 'bounces', 'brownlow_votes', 'time_on_ground_pct', 'uncontested_possessions',
];
export function byStatOrder<T>(items: readonly T[], key: (item: T) => string): T[] {
  const rank = (item: T) => {
    const i = ORDER.indexOf(key(item));
    return i < 0 ? ORDER.length : i;
  };
  return [...items].sort((a, b) => rank(a) - rank(b));
}

/** A percentage has an average but no meaningful sum. */
export const averageOnly = (key: string) => key.endsWith('_pct');
export const lowerIsBetter = (key: string) => key === 'clangers' || key === 'frees_against';
