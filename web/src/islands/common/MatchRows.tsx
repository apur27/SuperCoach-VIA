import type { MatchSummary } from '../../lib/contracts';
import { encodeId, withBase } from '../../lib/ids';
import { formatDateOnly, formatLocalStart } from '../../lib/format';
import { isReplay, resultLine, stageText, teamScoreText } from '../../lib/matches';
import { siteBase } from './runtime';

export function MatchRowsTable({ matches, caption }: { matches: MatchSummary[]; caption: string }) {
  const base = siteBase();
  return (
    <>
    <p className="scroll-hint" id="matches-scroll-hint">Scroll sideways for more columns</p>
    <div aria-describedby="matches-scroll-hint" className="table-wrap" tabIndex={0} role="region" aria-label={`Scrollable table: ${caption}`}>
      <table className="match-list">
        <caption>{caption}</caption>
        <thead><tr><th scope="col" className="row-identity">Match</th><th scope="col">Result</th><th scope="col" className="num col-optional">Home</th><th scope="col" className="num col-optional">Away</th><th scope="col" className="col-optional">Stage</th><th scope="col" className="col-optional">Date (ground time)</th></tr></thead>
        <tbody>
          {matches.map((m) => (
            <tr key={m.match_id}>
              <th scope="row" className="row-identity"><a href={withBase(base, `match/?id=${encodeId(m.match_id)}`)}>{m.home.name} v {m.away.name}</a><span className="muted cell-note phone-only">{stageText(m.stage_label, m.stage_type)}{isReplay(m) ? ' (replay)' : ''}, {m.local_start ? formatLocalStart(m.local_start).replace(` ${m.season},`, ',') : formatDateOnly(m.match_date)}</span></th>
              <td>{resultLine(m)}{m.home.score !== null && m.away.score !== null ? <span className="muted cell-note phone-only">{teamScoreText(m.home)} to {teamScoreText(m.away)}</span> : null}</td>
              <td className="num col-optional">{m.status === 'scheduled' ? '—' : teamScoreText(m.home)}</td>
              <td className="num col-optional">{m.status === 'scheduled' ? '—' : teamScoreText(m.away)}</td>
              <td className="col-optional">{stageText(m.stage_label, m.stage_type)}{isReplay(m) ? ' (replay)' : ''}</td>
              <td className="col-optional">{m.local_start ? formatLocalStart(m.local_start) : formatDateOnly(m.match_date)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
    </>
  );
}
