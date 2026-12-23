import { useEffect, useState } from 'react';
import type { PlayerDetail } from '../lib/contracts';
import { decodeKey, encodeId, parsePlayerIdParam, withBase } from '../lib/ids';
import { formatStat } from '../lib/format';
import { toCsv } from '../lib/csv';
import { classifyError, getLoader, siteBase, useUrlSearch, type ErrorKind } from './common/runtime';
import { announceReleaseUnavailable } from '../lib/prefs';
import { NoScriptNotice } from './common/NoScript';
import { downloadText } from './common/download';
import { LineChart } from './common/Charts';
import { expandStats } from '../lib/stats';
import { averageOnly, byStatOrder, lowerIsBetter, statLabel } from '../lib/stat-label';
import { PlayerPicker } from './common/PlayerPicker';

const MAX = 4;
type Entry = { key: string; id: string; state: 'loading' } | { key: string; id: string; state: 'ok'; p: PlayerDetail } | { key: string; id: string; state: 'error'; kind: ErrorKind };

export function parseCompareParam(raw: string | null): { keys: string[]; ignored: number } {
  const parts = (raw ?? '').split(',').map((s) => s.trim()).filter(Boolean);
  const keys: string[] = [];
  let ignored = 0;
  for (const part of parts) {
    const parsed = parsePlayerIdParam(part);
    if (!parsed || keys.includes(parsed.key) || keys.length >= MAX) ignored += 1;
    else keys.push(parsed.key);
  }
  return { keys, ignored };
}

export default function CompareView({ downloadHref }: { downloadHref: string }) {
  const [search, setSearch] = useUrlSearch();
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const { keys, ignored } = parseCompareParam(new URLSearchParams(search).get('players'));
  const [entries, setEntries] = useState<Entry[]>([]);
  const keyStr = keys.join(',');
  useEffect(() => {
    if (!ready) return undefined;
    const ac = new AbortController();
    setEntries(keys.map((key) => ({ key, id: decodeKey(key), state: 'loading' })));
    keys.forEach((key, i) => {
      getLoader()
        .then((l) => l.load('player_detail', `players/${key}.json`, { signal: ac.signal }))
        .then((p) => !ac.signal.aborted && setEntries((prev) => prev.map((e, j) => (j === i ? { key, id: p.id, state: 'ok', p } : e))))
        .catch((err: unknown) => {
          if (ac.signal.aborted) return;
          const c = classifyError(err);
          if (c.kind === 'release') announceReleaseUnavailable();
          setEntries((prev) => prev.map((e, j) => (j === i ? { key, id: e.id, state: 'error', kind: c.kind } : e)));
        });
    });
    return () => ac.abort();
  }, [keyStr, ready]);

  const base = siteBase();
  if (!ready) return <NoScriptNotice what="comparison" href={downloadHref} linkText="download all player data (CSV)" />;
  const setKeys = (next: string[], as = new URLSearchParams(search).get('scope')) => setSearch(next.length ? `?players=${next.join(',')}${as === 'career' ? '&scope=career' : ''}` : '');
  const players = entries.filter((e): e is Extract<Entry, { state: 'ok' }> => e.state === 'ok').map((e) => e.p);
  const latest = (p: PlayerDetail) => p.seasons.reduce<PlayerDetail['seasons'][number] | null>((a, b) => (a && a.season > b.season ? a : b), null);
  // One season for everyone, or the choice is not offered: averages from different years are not one season.
  const seasons = new Set(players.map((p) => latest(p)?.season ?? null));
  const season = seasons.size === 1 ? [...seasons][0]! : null;
  const scope = season !== null && new URLSearchParams(search).get('scope') !== 'career' ? 'season' : 'career';
  const scopeLabel = scope === 'season' ? `${season} season` : 'Career';
  const gamesOf = (p: PlayerDetail) => (scope === 'season' ? latest(p)?.games ?? 0 : p.career_games);
  const careers = new Map(players.map((p) => {
    const line = scope === 'season' ? latest(p) : null;
    return [p.id, expandStats(p.stat_names, line?.stats ?? p.career, gamesOf(p))];
  }));
  const careerOf = (p: PlayerDetail) => careers.get(p.id) ?? [];
  const statNames = players.length ? players.map((p) => new Set(careerOf(p).map((s) => s.stat))).reduce((a, b) => new Set([...a].filter((x) => b.has(x)))) : new Set<string>();
  const common = byStatOrder([...statNames], (s) => s);
  const warnings: string[] = [];
  if (ignored) warnings.push(`${ignored} player ID(s) ignored: invalid, duplicate, or more than ${MAX}.`);
  const firsts = players.filter((p) => p.seasons.length > 0).map((p) => Math.min(...p.seasons.map((s) => s.season)));
  if (firsts.length > 1 && Math.max(...firsts) - Math.min(...firsts) >= 15) warnings.push('These players come from different eras; statistics recorded and game styles differ, so direct comparison is limited.');
  const enough = scope === 'season' ? 5 : 20;
  const small = players.filter((p) => gamesOf(p) < enough);
  if (small.length) warnings.push(`Small samples (under ${enough} games): ${small.map((p) => p.name).join(', ')}.`);
  const lowCov = players.filter((p) => careerOf(p).some((s) => s.coverage !== null && s.coverage < 0.9) || careerOf(p).some((s) => s.coverage === null));
  if (lowCov.length) warnings.push(`Incomplete statistics coverage for: ${lowCov.map((p) => p.name).join(', ')}.`);
  const shareUrl = typeof window === 'undefined' ? '' : window.location.href;
  const exportCsv = () => {
    const header = ['statistic', ...players.flatMap((p) => [`${p.name} per game`, `${p.name} games with data`, `${p.name} coverage`])];
    const rows = common.map((stat) => [stat, ...players.flatMap((p) => {
      const s = careerOf(p).find((x) => x.stat === stat)!;
      return [s.mean, s.observed_games, s.coverage];
    })]);
    downloadText(`supercoach-via-comparison-${season !== null && scope === 'season' ? season : 'career'}.csv`, toCsv(header, rows), 'text/csv');
  };

  return (
    <div className="stack">
      <PlayerPicker id="compare-add" label={keys.length ? 'Add a player' : 'Find a player'} hint={keys.length >= MAX ? 'Four players is the most. Remove one to add another.' : 'Choose up to four players.'} disabled={keys.length >= MAX} onPick={(p) => { if (!keys.includes(p.key)) setKeys([...keys, p.key]); }} />
      {warnings.length ? <div className="banner banner-stale" data-testid="compare-warnings"><ul>{warnings.map((w) => <li key={w}>{w}</li>)}</ul></div> : null}
      <ul className="cluster list-plain compare-chips" aria-label="Players being compared">
        {entries.map((e) => (
          <li key={e.key}>
            {e.state === 'ok' ? <a href={withBase(base, `player/?id=${encodeId(e.p.id)}`)}>{e.p.name}</a> : e.state === 'loading' ? <span role="status">Loading {e.id}…</span> : <span className="missing">{e.kind === 'notfound' ? `${e.id}: not in this release` : `${e.id}: could not load`}</span>}{' '}
            <button type="button" className="secondary small" aria-label={`Remove ${e.state === 'ok' ? e.p.name : e.id}`} onClick={() => setKeys(keys.filter((k) => k !== e.key))}>Remove</button>
          </li>
        ))}
      </ul>
      {players.length > 0 ? (
        <>
          {season !== null ? (
            <div className="segmented" role="group" aria-label="Which games to compare">
              {(['season', 'career'] as const).map((s) => <button key={s} type="button" aria-pressed={s === scope} className={s === scope ? '' : 'secondary'} onClick={() => setKeys(keys, s)}>{s === 'season' ? `${season} season` : 'Career'}</button>)}
            </div>
          ) : null}
          <p className="scroll-hint" id="compare-scroll-hint">Scroll sideways for more columns</p>
          <div aria-describedby="compare-scroll-hint" className="table-wrap" tabIndex={0} role="region" aria-label={`Scrollable table: ${scopeLabel} comparison`}>
            <table className="versus">
              <caption>{scopeLabel} comparison, average per game{players.length > 1 ? '. The best average is marked ●' : ''}</caption>
              <thead>
                <tr><th scope="col" className="row-identity">Statistic</th>{players.map((p) => <th scope="col" className="num" key={p.id}>{p.name}</th>)}</tr>
              </thead>
              <tbody>
                <tr><th scope="row" className="row-identity">Games</th>{players.map((p) => <td className="num" key={p.id}>{gamesOf(p)}</td>)}</tr>
                {scope === 'career' ? <tr><th scope="row" className="row-identity">Seasons</th>{players.map((p) => <td className="num" key={p.id}>{p.seasons.length ? `${Math.min(...p.seasons.map((s) => s.season))}–${Math.max(...p.seasons.map((s) => s.season))}` : <span className="missing">not recorded</span>}</td>)}</tr> : null}
                {common.map((stat) => {
                  const cells = players.map((p) => careerOf(p).find((x) => x.stat === stat)!);
                  const shown = cells.map((s) => (s.mean === null ? null : Math.round(s.mean * 10) / 10));
                  const values = shown.filter((v): v is number => v !== null);
                  const best = averageOnly(stat) || values.length < 2 ? null : lowerIsBetter(stat) ? Math.min(...values) : Math.max(...values);
                  const tied = values.every((v) => v === best);
                  return (
                    <tr key={stat}>
                      <th scope="row" className="row-identity">{statLabel(stat)}</th>
                      {cells.map((s, i) => {
                        const wins = !tied && best !== null && shown[i] === best;
                        return (
                          <td className={wins ? 'num is-best' : 'num'} key={players[i]!.id}>
                            {s.mean === null ? <span className="missing">not recorded</span> : <>{wins ? <><span aria-hidden="true">● </span><span className="visually-hidden">Best: </span></> : null}{formatStat(s.mean, 1)}</>}
                            {s.coverage !== null && s.coverage < 1 ? <span className="muted cell-note">{s.observed_games} of {s.eligible_games} games</span> : null}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
                {players.some((p) => p.forecast) ? <tr><th scope="row" className="row-identity">Current forecast</th>{players.map((p) => <td className="num" key={p.id}>{p.forecast ? `${formatStat(p.forecast.predicted_disposals, 1)} disposals` : <span className="missing">none</span>}</td>)}</tr> : null}
              </tbody>
            </table>
          </div>
          {common.includes('disposals') ? (
            <LineChart id="compare-chart" title="Disposals per game by season" description="Season mean disposals for each compared player" xLabel="Season" yLabel="Disposals per game"
              series={players.map((p) => ({ name: p.name, points: [...p.seasons].sort((a, b) => a.season - b.season).map((s) => ({ x: String(s.season), y: expandStats(p.stat_names, s.stats, s.games).find((x) => x.stat === 'disposals')?.mean ?? null })) }))} />
          ) : null}
          <div className="field">
            <label htmlFor="share-url">Shareable link</label>
            <input id="share-url" type="text" readOnly value={shareUrl} onFocus={(e) => e.target.select()} />
          </div>
          <div className="cluster">
            <button type="button" className="secondary" onClick={() => void navigator.clipboard?.writeText(shareUrl)}>Copy link</button>
            <button type="button" className="secondary" onClick={exportCsv}>Download comparison CSV ({scopeLabel}, {players.length} players)</button>
          </div>
        </>
      ) : null}
    </div>
  );
}
