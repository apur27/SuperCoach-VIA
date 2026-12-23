import { useEffect, useState } from 'react';
import type { PlayerDetail, PlayerSeasonGames, PredictionRow, StatValue } from '../lib/contracts';
import { encodeId, parsePlayerIdParam, withBase } from '../lib/ids';
import { formatDateOnly, formatPercent, formatStat } from '../lib/format';
import { byStatOrder, statLabel } from '../lib/stat-label';
import { formSummary, hitRates } from '../lib/form';
import { Bar } from './common/Bar';
import { stageText } from '../lib/matches';
import { DataState } from './common/DataState';
import { siteBase, useHeading, useResource, useUrlSearch } from './common/runtime';
import { StatTable } from './common/StatTable';
import { Stat } from './common/Stat';
import { LineChart } from './common/Charts';
import { Instant } from './common/Instant';
import { WatchButton } from './common/watch';
import { NoScriptNotice } from './common/NoScript';
import { applyMatchFacts, expandStats, gameRows, type GameRow } from '../lib/stats';
import { compareGames, compareText, formatCompareParam, parseCompareParam, signed } from '../lib/compare-games';
import type { MatchIndex } from '../lib/contracts';

const QUALITY: Record<PlayerDetail['birth_date_quality'], string> = {
  source: 'from source', legacy_filename: 'from legacy file name (unverified)', conflicting: 'sources conflict', unknown: 'unknown',
};

export default function PlayerView({ downloadHref }: { downloadHref: string }) {
  const [search] = useUrlSearch();
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const raw = new URLSearchParams(search).get('id');
  const parsed = parsePlayerIdParam(raw);
  const detail = useResource('player_detail', ready && parsed ? `players/${parsed.key}.json` : null);
  useHeading(detail.state.status === 'success' ? detail.state.data.name : null);
  const base = siteBase();
  if (!ready) return <NoScriptNotice what="player profile" href={downloadHref} linkText="download all player data (CSV)" />;
  if (!parsed) {
    return (
      <div className="banner banner-info" data-state="invalid-id">
        <h2>Player not found</h2>
        <p>{raw ? 'That is not a valid player ID.' : 'No player was chosen.'} <a href={withBase(base, 'players/')}>Search all players</a>.</p>
      </div>
    );
  }
  return (
    <DataState
      state={detail.state} retry={detail.retry} what="player profile"
      notFound={<div className="banner banner-info" data-state="notfound"><h2>Player not found</h2><p>No player with ID <code>{parsed.id}</code> is in this release. It may have been merged or renamed. <a href={withBase(base, 'players/')}>Search all players</a>.</p></div>}
    >
      {(p) => <PlayerBody p={p} />}
    </DataState>
  );
}

function Forecast({ f }: { f: PredictionRow }) {
  return (
    <section aria-labelledby="fc-h" data-testid="player-forecast">
      <h2 id="fc-h">Current forecast</h2>
      <div className="card">
        <p><strong>{formatStat(f.predicted_disposals, 1)} predicted disposals</strong> v {f.opponent_name ?? 'opponent not recorded'} ({stageText(f.stage_label)} {f.season}){f.interval_low !== null && f.interval_high !== null ? `; ${formatStat((f.interval_level ?? 0) * 100)}% interval ${formatStat(f.interval_low, 1)}–${formatStat(f.interval_high, 1)}` : '; no interval available'}.</p>
        <p className="muted">Selection: {f.selection_status === 'confirmed' ? 'confirmed' : 'not confirmed'} ({f.eligibility_basis}). Based on {f.history_games} prior games. Kickoff {f.scheduled_at ? <Instant iso={f.scheduled_at} /> : (f.scheduled_local ?? 'not recorded')}.</p>
        {f.warnings.length ? <ul>{f.warnings.map((w) => <li key={w}>{w}</li>)}</ul> : null}
        <details className="provenance"><summary>Model</summary><p className="muted">Model {f.model_id}, origin {f.origin}.</p></details>
      </div>
    </section>
  );
}

const TILES = 8;

/** Season averages as buttons: each one opens that statistic in the chart and counts below. */
function Glance({ season, career, stat, setStat }: { season: StatValue[]; career: StatValue[]; stat: string; setStat: (s: string) => void }) {
  const shown = byStatOrder(season.filter((s) => s.mean !== null && (s.mean >= 0.05 || s.stat === stat)), (s) => s.stat).slice(0, TILES);
  return (
    <div className="tiles" role="group" aria-label="Season averages per game. Choose one to see it game by game">
      {shown.map((s) => {
        const before = career.find((c) => c.stat === s.stat)?.mean ?? null;
        const diff = before === null ? null : Math.round((s.mean! - before) * 10) / 10;
        return (
          <button type="button" key={s.stat} className="tile" aria-pressed={s.stat === stat} onClick={() => setStat(s.stat)}>
            <span className="tile-label">{statLabel(s.stat)}</span>
            <span className="tile-value">{formatStat(s.mean, 1)}</span>
            {diff === null ? null : <span className="tile-note">{diff === 0 ? 'same as career' : `${signed(diff)} v career`}</span>}
          </button>
        );
      })}
    </div>
  );
}

/** Counts of past games for one statistic. The heading and note say that this is not a forecast. */
function HowOften({ label, season, values }: { label: string; season: number; values: (number | null)[] }) {
  const s = formSummary(values);
  if (!s) return <p className="muted">No recorded games for this statistic.</p>;
  const rates = hitRates(values);
  const gap = s.last5 === null ? null : Math.round((s.last5 - s.mean) * 10) / 10;
  return (
    <section aria-labelledby="often-h" className="how-often" data-testid="how-often">
      <h3 id="often-h">How often in {season}</h3>
      <p><strong>{formatStat(s.low)} to {formatStat(s.high)}</strong> {label.toLowerCase()} in {s.inside} of {s.games} games.</p>
      {rates.length ? (
        <ul className="rates" aria-label={`${label}: games that reached each number`}>
          {rates.map((r) => <li key={r.line}><span className="rate-line">{r.line}+</span><Bar share={r.hits / r.games} /><span className="tabular"><strong>{formatPercent(r.hits / r.games, 0)}</strong> <span className="muted">{r.hits} of {r.games}</span></span></li>)}
        </ul>
      ) : null}
      {s.last5 === null || gap === null ? null : <p>Last 5 games: <strong>{formatStat(s.last5, 1)}</strong> <span className="muted">({gap === 0 ? 'same as' : `${signed(gap)} v`} the season average)</span></p>}
      <p className="muted small-note">These are results, not a forecast.</p>
    </section>
  );
}

function PlayerBody({ p }: { p: PlayerDetail }) {
  const seasons = [...p.seasons].sort((a, b) => b.season - a.season);
  const [search, setSearch] = useUrlSearch();
  const params = new URLSearchParams(search);
  const fromUrl = Number(params.get('season'));
  const season = seasons.some((s) => s.season === fromUrl) ? fromUrl : seasons[0]?.season ?? null;
  const setSeason = (next: number) => {
    const q = new URLSearchParams(search);
    q.set('season', String(next));
    q.delete('compare');
    setSearch(`?${q.toString()}`, 'replace');
  };
  const compare = parseCompareParam(params.get('compare'));
  const setCompare = (ids: string[]) => {
    const q = new URLSearchParams(search);
    if (season !== null) q.set('season', String(season));
    if (ids.length === 0) q.delete('compare');
    else q.set('compare', ids.length === 2 ? formatCompareParam(ids[0]!, ids[1]!) : ids[0]!);
    setSearch(`?${q.toString()}`, 'replace');
  };
  const picked = compare ?? (params.get('compare') && !params.get('compare')!.includes('~') ? [params.get('compare')!] : []);
  const line = seasons.find((s) => s.season === season) ?? null;
  const games = useResource('player_season_games', line ? line.games_resource : null);
  const base = siteBase();
  const career = expandStats(p.stat_names, p.career, p.career_games);
  const current = line ? expandStats(p.stat_names, line.stats, line.games) : [];
  const clubName = (id: string) => p.clubs.find((c) => c.club_id === id)?.name ?? id;
  const asked = params.get('stat');
  const stat = asked && current.some((s) => s.stat === asked && s.mean !== null) ? asked : byStatOrder(current.filter((s) => s.mean !== null), (s) => s.stat)[0]?.stat ?? null;
  const setStat = (next: string) => {
    const q = new URLSearchParams(search);
    q.set('stat', next);
    setSearch(`?${q.toString()}`, 'replace');
  };
  return (
    <div className="stack player-page">
      <p className="player-line">{p.clubs.map((c, i) => <span key={c.club_id}>{i ? ', ' : ''}<a href={withBase(base, `team/?id=${c.club_id}`)}>{c.name}</a></span>)}<span>{p.career_games} career games</span>{seasons.length ? <span>{seasons.at(-1)!.season === seasons[0]!.season ? seasons[0]!.season : `${seasons.at(-1)!.season}–${seasons[0]!.season}`}</span> : null}</p>
      <div className="cluster"><a className="button" href={withBase(base, `compare/?players=${p.key}`)}>Compare</a><WatchButton id={p.id} name={p.name} /></div>
      <nav className="cluster profile-sections" aria-label="Player sections">
        <a href="#log-h">{season === null ? 'Game log' : `${season} season`}</a>
        <a href="#seasons-h">Seasons</a>
        <a href="#career-h">Career statistics</a>
        <a href="#bio-h">Profile</a>
      </nav>
      {p.forecast ? <Forecast f={p.forecast} /> : <p className="muted" data-testid="player-forecast">No current forecast. See <a href={withBase(base, 'predictions/')}>Predictions</a> for the reason.</p>}
      <section aria-labelledby="log-h">
        <h2 id="log-h">{season === null ? 'Game log' : `${season} season`}</h2>
        {seasons.length === 0 ? <p className="muted">No seasons recorded.</p> : (
          <>
            <div className="field">
              <label htmlFor="log-season">Season</label>
              <select id="log-season" value={season ?? ''} onChange={(e) => setSeason(Number(e.target.value))}>
                {seasons.map((s) => <option key={s.season} value={s.season}>{s.season}</option>)}
              </select>
            </div>
            {stat ? <Glance season={current} career={career} stat={stat} setStat={setStat} /> : null}
            <DataState state={games.state} retry={games.retry} what="game log">
              {(g) => <GameLog g={g} stat={stat} picked={picked} setPicked={setCompare} />}
            </DataState>
          </>
        )}
      </section>
      <section aria-labelledby="seasons-h">
        <h2 id="seasons-h">Seasons</h2>
        <p className="scroll-hint" id="seasons-scroll-hint">Scroll sideways for more columns</p>
        <div aria-describedby="seasons-scroll-hint" className="table-wrap player-data-table season-table" tabIndex={0} role="region" aria-label="Scrollable table: Season summary">
          <table>
            <caption>Average per game in each season</caption>
            <thead><tr><th scope="col" className="row-identity">Season</th><th scope="col">Clubs</th><th scope="col" className="num">Games</th>{byStatOrder(p.stat_names, (n) => n).map((n) => <th scope="col" className="num" key={n} aria-label={`${statLabel(n)} per game`}>{statLabel(n)}</th>)}</tr></thead>
            <tbody>
              {seasons.map((s) => (
                <tr key={s.season}><th scope="row" className="row-identity">{s.season}</th><td>{s.clubs.map(clubName).join(', ')}</td><td className="num">{s.games}</td>{byStatOrder(expandStats(p.stat_names, s.stats, s.games), (st) => st.stat).map((st) => <td className="num" key={st.stat}><Stat value={st.mean} digits={1} /></td>)}</tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <section aria-labelledby="career-h">
        <h2 id="career-h">Career statistics</h2>
        <StatTable caption="Career statistics" stats={career} />
      </section>
      <section aria-labelledby="bio-h">
        <h2 id="bio-h">Profile</h2>
        <dl className="grid profile-facts">
          <div><dt className="muted">Born</dt><dd>{formatDateOnly(p.birth_date)} <span className="muted">({QUALITY[p.birth_date_quality]})</span></dd></div>
          <div><dt className="muted">Debut</dt><dd>{formatDateOnly(p.debut_date)}</dd></div>
          <div><dt className="muted">Height</dt><dd>{p.height_cm === null ? <span className="missing">not recorded</span> : `${formatStat(p.height_cm)} cm`}</dd></div>
          <div><dt className="muted">Weight</dt><dd>{p.weight_kg === null ? <span className="missing">not recorded</span> : `${formatStat(p.weight_kg)} kg`}</dd></div>
          <div><dt className="muted">Career games</dt><dd className="tabular">{p.career_games}{p.career_counter_max !== null && p.career_counter_max !== p.career_games ? ` (source career counter: ${p.career_counter_max})` : ''}</dd></div>
          {p.aliases.length ? <div><dt className="muted">Also known as</dt><dd>{p.aliases.join(', ')}</dd></div> : null}
        </dl>
        <details className="provenance">
          <summary>Where these numbers come from</summary>
          <p className="muted">Coverage: {p.coverage_note} Identity: {p.identity_status}. Sources: {p.sources.map((s) => s.label + (s.note ? ` (${s.note})` : '')).join('; ')}. <a href={withBase(base, 'methodology/')}>Methodology</a>.</p>
        </details>
      </section>
    </div>
  );
}

interface Picking { stat: string | null; picked: readonly string[]; setPicked: (ids: string[]) => void }

function GameLog({ g, stat, picked, setPicked }: { g: PlayerSeasonGames } & Picking) {
  const facts = useResource('match_index', g.match_facts ?? null);
  if (g.match_facts) {
    return (
      <DataState state={facts.state} retry={facts.retry} what="match list">
        {(idx) => <GameLogTable g={g} rows={applyMatchFacts(gameRows(g.games), idx)} index={idx} stat={stat} picked={picked} setPicked={setPicked} />}
      </DataState>
    );
  }
  return <GameLogTable g={g} rows={gameRows(g.games)} index={null} stat={stat} picked={picked} setPicked={setPicked} />;
}

function GameLogTable({ g, rows, index, stat, picked, setPicked }: { g: PlayerSeasonGames; rows: GameRow[]; index: MatchIndex | null } & Picking) {
  const base = siteBase();
  const columns = byStatOrder(g.stat_columns.map((name, i) => ({ name, i })), (c) => c.name);
  const main = columns.find((c) => c.name === stat) ?? columns[0];
  const values = main ? rows.map((r) => r.stats[main.i] ?? null) : [];
  const mean = formSummary(values)?.mean;
  const chosen = picked.filter((id) => rows.some((r) => r.match_id === id));
  const toggle = (id: string) => setPicked(chosen.includes(id) ? chosen.filter((x) => x !== id) : [...chosen, id].slice(0, 2));
  const pair = chosen.length === 2
    ? (rows.filter((r) => chosen.includes(r.match_id)).sort((a, b) => (a.match_date ?? '').localeCompare(b.match_date ?? '')) as [GameRow, GameRow])
    : null;
  return (
    <div className="stack">
      {main ? (
        <div className="form-panel">
          <LineChart
            id={`form-${g.season}`} title={`${g.season} form: ${statLabel(main.name).toLowerCase()} by game`} description={`${statLabel(main.name)} in each ${g.season} game in order`}
            xLabel="Game" yLabel={statLabel(main.name)} reference={mean === undefined ? undefined : { label: 'Season average', value: Math.round(mean * 10) / 10 }}
            series={[{ name: statLabel(main.name), points: rows.map((x, i) => ({ x: `G${i + 1}`, y: values[i] ?? null, note: `${formatDateOnly(x.match_date)}${x.opponent_name ? ` v ${x.opponent_name}` : ''}` })) }]}
          />
          <HowOften label={statLabel(main.name)} season={g.season} values={values} />
        </div>
      ) : null}
      <section aria-labelledby="cmp-h" className="game-compare" data-testid="game-compare">
        <h3 id="cmp-h">Compare two games</h3>
        {pair ? <ComparePanel g={g} a={pair[0]} b={pair[1]} index={index} onClear={() => setPicked([])} /> : (
          <p className="muted" aria-live="polite">{chosen.length === 1 ? 'One game chosen. Choose one more game in the table below.' : 'Tick two games in the Compare column of the table below. The link to this page keeps your choice.'}</p>
        )}
      </section>
      <p className="scroll-hint" id="log-scroll-hint">Scroll sideways for more columns</p>
      <div aria-describedby="log-scroll-hint" className="table-wrap player-data-table" tabIndex={0} role="region" aria-label={`Scrollable table: ${`${g.season} game log`}`}>
        <table>
          <caption>{g.season} game log</caption>
          <thead><tr><th scope="col">Compare</th><th scope="col" className="row-identity">Date</th>{main ? <th scope="col" className="num">{statLabel(main.name)}</th> : null}<th scope="col">Opponent</th><th scope="col">Result</th><th scope="col">Stage</th>{columns.filter((c) => c !== main).map((c) => <th scope="col" className="num" key={c.name}>{statLabel(c.name)}</th>)}</tr></thead>
          <tbody>
            {rows.map((x) => {
              const on = chosen.includes(x.match_id);
              return (
                <tr key={x.match_id} className={on ? 'is-compared' : undefined}>
                  <td><input type="checkbox" checked={on} disabled={!on && chosen.length >= 2} onChange={() => toggle(x.match_id)} aria-label={`Compare the game on ${formatDateOnly(x.match_date)}${x.opponent_name ? ` against ${x.opponent_name}` : ''}`} /></td>
                  <th scope="row" className="row-identity"><a href={withBase(base, `match/?id=${encodeId(x.match_id)}`)}>{formatDateOnly(x.match_date)}</a>{x.date_quality !== 'fixture_verified' && x.date_quality !== 'source' ? <span className="muted"> ({x.date_quality})</span> : null}</th>
                  {main ? <td className="num is-main"><Stat value={x.stats[main.i] ?? null} /></td> : null}
                  <td>{x.opponent_name ?? <span className="missing">not recorded</span>}</td>
                  <td>{x.result ?? <span className="missing">not recorded</span>}</td>
                  <td>{stageText(x.stage_label)}</td>
                  {columns.filter((c) => c !== main).map((c) => <td className="num" key={c.name}><Stat value={x.stats[c.i] ?? null} /></td>)}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function ComparePanel({ g, a, b, index, onClear }: { g: PlayerSeasonGames; a: GameRow; b: GameRow; index: MatchIndex | null; onClear: () => void }) {
  const base = siteBase();
  const rows = compareGames(g.stat_columns, a, b);
  const text = compareText(g.stat_columns, a, b);
  const venue = (r: GameRow) => index?.matches.find((m) => m.match_id === r.match_id)?.venue ?? null;
  const head = (r: GameRow, n: string) => (
    <th scope="col" className="num">
      Game {n}: <a href={withBase(base, `match/?id=${encodeId(r.match_id)}`)}>{formatDateOnly(r.match_date)}</a>
      <span className="compare-sub">v {r.opponent_name ?? 'opponent not recorded'}, {venue(r) ?? 'venue not in the game log'}{r.stage_label ? `, ${stageText(r.stage_label)}` : ''}</span>
    </th>
  );
  const cell = (v: number | null, unit: string) => (v === null ? <span className="missing">not recorded</span> : `${formatStat(v)}${unit}`);
  return (
    <div className="stack">
      <div className="table-wrap" tabIndex={0} role="region" aria-label="Scrollable table: game comparison">
        <table className="compare-table">
          <caption>Two {g.season} games compared. Difference is game B minus game A.</caption>
          <thead><tr><th scope="col">Statistic</th>{head(a, 'A')}{head(b, 'B')}<th scope="col" className="num">Difference</th></tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.stat}>
                <th scope="row"><a href={withBase(base, `methodology/#def-${r.stat}`)}>{r.label}</a></th>
                <td className="num">{cell(r.a, r.unit)}</td>
                <td className="num">{cell(r.b, r.unit)}</td>
                <td className="num">{r.diff === null ? <span className="missing">{r.inLog ? 'not recorded in both games' : 'not recorded in this season'}</span> : `${signed(r.diff)}${r.diffUnit ? ` ${r.diffUnit}` : ''}`}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p data-testid="compare-fact">{text.fact}</p>
      <p className="muted" data-testid="compare-limitation">Limitation: {text.limitation} <a href={withBase(base, 'methodology/#metric-definitions')}>Metric definitions</a>.</p>
      <p data-testid="compare-follow-up">Check next: {text.followUp}</p>
      <div className="cluster"><button type="button" className="button secondary" onClick={onClear}>Clear comparison</button></div>
    </div>
  );
}
