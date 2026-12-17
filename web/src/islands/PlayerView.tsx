import { useEffect, useState } from 'react';
import type { PlayerDetail, PlayerSeasonGames, PredictionRow } from '../lib/contracts';
import { encodeId, parsePlayerIdParam, withBase } from '../lib/ids';
import { formatDateOnly, formatStat } from '../lib/format';
import { statLabel } from '../lib/stat-label';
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

function Forecast({ f }: { f: PredictionRow | null }) {
  const base = siteBase();
  return (
    <section aria-labelledby="fc-h" data-testid="player-forecast">
      <h2 id="fc-h">Current forecast</h2>
      {f ? (
        <div className="card">
          <p><strong>{formatStat(f.predicted_disposals, 1)} predicted disposals</strong> v {f.opponent_name ?? 'opponent not recorded'} ({stageText(f.stage_label)} {f.season}){f.interval_low !== null && f.interval_high !== null ? `; ${formatStat((f.interval_level ?? 0) * 100)}% interval ${formatStat(f.interval_low, 1)}–${formatStat(f.interval_high, 1)}` : '; no interval available'}.</p>
          <p className="muted">Selection: {f.selection_status === 'confirmed' ? 'confirmed' : 'not confirmed'} ({f.eligibility_basis}). Based on {f.history_games} prior games. Kickoff {f.scheduled_at ? <Instant iso={f.scheduled_at} /> : (f.scheduled_local ?? 'not recorded')}. Model {f.model_id}, origin {f.origin}.</p>
          {f.warnings.length ? <ul>{f.warnings.map((w) => <li key={w}>{w}</li>)}</ul> : null}
        </div>
      ) : (
        <p>No current forecast for this player in this release. See <a href={withBase(base, 'predictions/')}>Predictions</a> for the forecast status.</p>
      )}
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
  return (
    <div className="stack">
      <div className="cluster"><WatchButton id={p.id} name={p.name} /></div>
      <nav className="cluster profile-sections" aria-label="Player sections">
        <a className="button secondary" href="#career-h">Career statistics</a>
        <a className="button secondary" href="#seasons-h">Seasons</a>
        <a className="button secondary" href="#log-h">Game log</a>
      </nav>
      <section aria-labelledby="bio-h">
        <h2 id="bio-h">Profile</h2>
        <dl className="grid profile-facts">
          <div><dt className="muted">Born</dt><dd>{formatDateOnly(p.birth_date)} <span className="muted">({QUALITY[p.birth_date_quality]})</span></dd></div>
          <div><dt className="muted">Debut</dt><dd>{formatDateOnly(p.debut_date)}</dd></div>
          <div><dt className="muted">Height</dt><dd>{p.height_cm === null ? <span className="missing">not recorded</span> : `${formatStat(p.height_cm)} cm`}</dd></div>
          <div><dt className="muted">Weight</dt><dd>{p.weight_kg === null ? <span className="missing">not recorded</span> : `${formatStat(p.weight_kg)} kg`}</dd></div>
          <div><dt className="muted">Clubs</dt><dd>{p.clubs.map((c, i) => <span key={c.club_id}>{i ? ', ' : ''}<a href={withBase(base, `team/?id=${c.club_id}`)}>{c.name}</a></span>)}</dd></div>
          <div><dt className="muted">Career games (rows)</dt><dd className="tabular">{p.career_games}{p.career_counter_max !== null && p.career_counter_max !== p.career_games ? ` (source career counter: ${p.career_counter_max})` : ''}</dd></div>
          <div><dt className="muted">Identity</dt><dd>{p.identity_status}{p.aliases.length ? `; also known as ${p.aliases.join(', ')}` : ''}</dd></div>
        </dl>
        <p className="muted">Coverage: {p.coverage_note} Sources: {p.sources.map((s) => s.label + (s.note ? ` (${s.note})` : '')).join('; ')}. <a href={withBase(base, 'methodology/')}>Methodology</a>.</p>
      </section>
      <Forecast f={p.forecast} />
      <section aria-labelledby="career-h">
        <h2 id="career-h">Career statistics</h2>
        <StatTable caption="Career statistics" stats={expandStats(p.stat_names, p.career, p.career_games)} />
      </section>
      <section aria-labelledby="seasons-h">
        <h2 id="seasons-h">Seasons</h2>
        <p className="scroll-hint" id="seasons-scroll-hint">Scroll sideways for more columns</p>
        <div aria-describedby="seasons-scroll-hint" className="table-wrap player-data-table season-table" tabIndex={0} role="region" aria-label="Scrollable table: Season summary">
          <table>
            <caption>Season-by-season summary</caption>
            <thead><tr><th scope="col" className="row-identity">Season</th><th scope="col">Clubs</th><th scope="col" className="num">Games</th>{p.stat_names.map((n) => <th scope="col" className="num" key={n}>{statLabel(n)} per game</th>)}</tr></thead>
            <tbody>
              {seasons.map((s) => (
                <tr key={s.season}><th scope="row" className="row-identity">{s.season}</th><td>{s.clubs.join(', ')}</td><td className="num">{s.games}</td>{expandStats(p.stat_names, s.stats, s.games).map((st) => <td className="num" key={st.stat}><Stat value={st.mean} digits={1} /></td>)}</tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <section aria-labelledby="log-h">
        <h2 id="log-h">Game log</h2>
        {seasons.length === 0 ? <p className="muted">No seasons recorded.</p> : (
          <>
            <div className="field">
              <label htmlFor="log-season">Season</label>
              <select id="log-season" value={season ?? ''} onChange={(e) => setSeason(Number(e.target.value))}>
                {seasons.map((s) => <option key={s.season} value={s.season}>{s.season}</option>)}
              </select>
            </div>
            <DataState state={games.state} retry={games.retry} what="game log">
              {(g) => <GameLog g={g} picked={picked} setPicked={setCompare} />}
            </DataState>
          </>
        )}
      </section>
    </div>
  );
}

interface Picking { picked: readonly string[]; setPicked: (ids: string[]) => void }

function GameLog({ g, picked, setPicked }: { g: PlayerSeasonGames } & Picking) {
  const facts = useResource('match_index', g.match_facts ?? null);
  if (g.match_facts) {
    return (
      <DataState state={facts.state} retry={facts.retry} what="match list">
        {(idx) => <GameLogTable g={g} rows={applyMatchFacts(gameRows(g.games), idx)} index={idx} picked={picked} setPicked={setPicked} />}
      </DataState>
    );
  }
  return <GameLogTable g={g} rows={gameRows(g.games)} index={null} picked={picked} setPicked={setPicked} />;
}

function GameLogTable({ g, rows, index, picked, setPicked }: { g: PlayerSeasonGames; rows: GameRow[]; index: MatchIndex | null } & Picking) {
  const base = siteBase();
  const main = g.stat_columns.includes('disposals') ? 'disposals' : g.stat_columns[0];
  const chosen = picked.filter((id) => rows.some((r) => r.match_id === id));
  const toggle = (id: string) => setPicked(chosen.includes(id) ? chosen.filter((x) => x !== id) : [...chosen, id].slice(0, 2));
  const pair = chosen.length === 2
    ? (rows.filter((r) => chosen.includes(r.match_id)).sort((a, b) => (a.match_date ?? '').localeCompare(b.match_date ?? '')) as [GameRow, GameRow])
    : null;
  return (
    <div className="stack">
      {main ? (
        <LineChart
          id={`form-${g.season}`} title={`${g.season} form: ${main} by game`} description={`${main} in each ${g.season} game in order`}
          xLabel="Game" yLabel={main} series={[{ name: main, points: rows.map((x, i) => ({ x: `G${i + 1}`, y: x.stats[g.stat_columns.indexOf(main)] ?? null })) }]}
        />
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
          <thead><tr><th scope="col">Compare</th><th scope="col" className="row-identity">Date</th><th scope="col">Stage</th><th scope="col">Opponent</th><th scope="col">Result</th>{g.stat_columns.map((c) => <th scope="col" className="num" key={c}>{statLabel(c)}</th>)}</tr></thead>
          <tbody>
            {rows.map((x) => {
              const on = chosen.includes(x.match_id);
              return (
                <tr key={x.match_id} className={on ? 'is-compared' : undefined}>
                  <td><input type="checkbox" checked={on} disabled={!on && chosen.length >= 2} onChange={() => toggle(x.match_id)} aria-label={`Compare the game on ${formatDateOnly(x.match_date)}${x.opponent_name ? ` against ${x.opponent_name}` : ''}`} /></td>
                  <th scope="row" className="row-identity"><a href={withBase(base, `match/?id=${encodeId(x.match_id)}`)}>{formatDateOnly(x.match_date)}</a>{x.date_quality !== 'fixture_verified' && x.date_quality !== 'source' ? <span className="muted"> ({x.date_quality})</span> : null}</th>
                  <td>{x.stage_label}</td>
                  <td>{x.opponent_name ?? <span className="missing">not recorded</span>}</td>
                  <td>{x.result ?? <span className="missing">not recorded</span>}</td>
                  {g.stat_columns.map((c, i) => <td className="num" key={c}><Stat value={x.stats[i] ?? null} /></td>)}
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
