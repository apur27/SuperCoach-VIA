import { useId } from 'react';
import type { StatValue } from '../../lib/contracts';
import { formatPercent } from '../../lib/format';
import { averageOnly, byStatOrder, statLabel } from '../../lib/stat-label';
import { Stat } from './Stat';

/** StatValues with denominators and coverage; null totals are "not recorded". */
export function StatTable({ caption, stats }: { caption: string; stats: StatValue[] }) {
  const hintId = useId();
  if (!stats.length) return <p className="muted">No statistics recorded.</p>;
  return (
    <>
      <p className="scroll-hint" id={hintId}>Scroll sideways for more columns</p>
      <div aria-describedby={hintId} className="table-wrap" tabIndex={0} role="region" aria-label={`Scrollable table: ${caption}`}>
        <table>
          <caption>{caption}</caption>
          <thead>
            <tr><th scope="col" className="row-identity">Statistic</th><th scope="col" className="num">Total</th><th scope="col" className="num">Per game</th><th scope="col" className="num">Games with data</th><th scope="col" className="num">Coverage</th></tr>
          </thead>
          <tbody>
            {byStatOrder(stats, (s) => s.stat).map((s) => (
              <tr key={s.stat}>
                <th scope="row" className="row-identity">{statLabel(s.stat)}</th>
                <td className="num">{averageOnly(s.stat) ? <span className="muted">average only</span> : <Stat value={s.total} />}</td>
                <td className="num"><Stat value={s.mean} digits={1} /></td>
                <td className="num">{s.observed_games} of {s.eligible_games}</td>
                <td className="num">{s.coverage === null ? <span className="missing">not recorded</span> : formatPercent(s.coverage)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
