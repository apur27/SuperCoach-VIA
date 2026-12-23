import { useState } from 'react';
import { finals, type FinalSide, type PlayerLine } from '../lib/grand-finals';
import '../styles/team-sheet.css';

const lines = ['Backs', 'Half-backs', 'Centres', 'Followers', 'Half-forwards', 'Forwards'];
const places = [...lines.flatMap((name) => [name, name, name]), 'Interchange', 'Interchange', 'Interchange', 'Interchange', 'Substitute'];
const points = (s: FinalSide) => s.goals * 6 + s.behinds;
const total = (side: PlayerLine[]) => side.slice(0, 18).reduce((sum, p) => sum + p[2], 0);

function Jumper({ number }: { number: number }) {
  return <span className="jumper" aria-hidden="true"><span>{number}</span></span>;
}

export default function TeamSheet({ standalone = false }: { standalone?: boolean }) {
  const [index, setIndex] = useState(0);
  const side = finals[index]!;
  const opponent = index % 2 === 0 ? index + 1 : index - 1;
  const rival = finals[opponent]!;
  const [drafts, setDrafts] = useState<Record<number, PlayerLine[]>>({});
  const players = drafts[index] ?? side.players;
  const [focus, setFocus] = useState(10);
  const [swapping, setSwapping] = useState(false);
  const [name, number, count, kicks, handballs, sum, games] = players[focus]!;
  const original = side.players.indexOf(players[focus]!);
  const changed = players.some((p, i) => p !== side.players[i]);
  const difference = total(players) - total(side.players);
  const leaders = [...side.players].sort((a, b) => b[2] - a[2]).slice(0, 3);

  function choose(next: number) {
    setIndex(next);
    setFocus(10);
    setSwapping(false);
  }
  function select(slot: number) {
    if (swapping && slot !== focus) {
      const copy = [...players];
      copy[slot] = players[focus]!;
      copy[focus] = players[slot]!;
      setDrafts({ ...drafts, [index]: copy });
    }
    setFocus(slot);
    setSwapping(false);
  }
  function player(slot: number) {
    const [fullName, shirt, value] = players[slot]!;
    const short = fullName[0] + '. ' + fullName.slice(fullName.indexOf(' ') + 1);
    return <button type="button" key={slot} aria-pressed={focus === slot}
      aria-label={`${fullName}, number ${shirt}, ${places[slot]}, ${value} disposals`}
      onClick={() => select(slot)}>
      <Jumper number={shirt} />
      <span className="nameplate">{short} <b>{value}</b></span>
    </button>;
  }

  return <section id="team-sheet" className={standalone ? 'wrap' : undefined} data-club={side.club} aria-labelledby="sheet-title">
    <div className="sheet-heading">
      <div>
        <p className="kicker">MCG · {new Date(side.day + 'T00:00:00Z').toLocaleDateString('en-AU', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' })}</p>
        <h1 id="sheet-title">Grand Final teams</h1>
      </div>
      <div className="sheet-options">
        {standalone && <a href="#origin">The story ↓</a>}
        <label>Choose a team
          <select value={index} onChange={(e) => choose(Number(e.target.value))}>
            {finals.map((t, i) => <option key={i} value={i}>{t.year} · {t.club}</option>)}
          </select>
        </label>
      </div>
    </div>
    <div className="sheet-grid">
      <div className="tactics">
        <div className="pitch-head">
          <strong>{side.club}</strong>
          <span>{changed ? 'Your line-up' : 'Match line-up'} · Disposals</span>
        </div>
        <div className="mobile-pick">
          <a href="#sheet-stats">{swapping ? 'Pick a second player' : name}<small>{count} disposals · Your 18: {total(players)}</small></a>
          <button type="button" onClick={() => setSwapping(!swapping)}>{swapping ? 'Cancel' : 'Swap'}</button>
        </div>
        <div className="oval" aria-label="Selected 18" role="group">
          <svg viewBox="0 0 670 600" preserveAspectRatio="none" aria-hidden="true">
            <ellipse cx="335" cy="300" rx="326" ry="296" />
            <path d="M105 91Q335 315 565 91M105 509Q335 285 565 509M295 7v32h80V7M295 593v-32h80v32M222 200h226v200H222z" />
            <circle cx="335" cy="300" r="44"/><circle cx="335" cy="300" r="12"/>
            <path d="M291 300h88"/>
          </svg>
          {lines.map((line, i) => <div className="field-line" role="group" aria-label={line} key={line}>
            <span>{line}</span>
            {[0, 1, 2].map((offset) => player(i * 3 + offset))}
          </div>)}
        </div>
        <div className="bench">
          <div className="bench-label">Interchange <span>Sub</span></div>
          {[18, 19, 20, 21, 22].map(player)}
        </div>
      </div>
      <div className="match-notes">
        <div className="final-score">
          <div className="kicker">Full time <button type="button" onClick={() => choose(opponent)}>View opponent ↔</button></div>
          {[side, rival].map((t) => <div key={t.club} className={points(t) > points(t === side ? rival : side) ? 'won' : ''}>
            <span>{t.club}</span><small>{t.goals}.{t.behinds}</small><strong>{points(t)}</strong>
          </div>)}
        </div>
        <div id="sheet-stats" className="player-readout" aria-live="polite" aria-atomic="true">
          <p className="kicker">No. {number} · {places[focus]}{focus !== original && ` · Originally ${places[original]}`}</p>
          <h2>{name}</h2>
          <div className="equation" data-complete={kicks !== null && handballs !== null}>
            <span><b>{kicks ?? '—'}</b> Kicks</span>
            <span><b>{handballs ?? '—'}</b> Handballs</span>
            <span><b>{count}</b> Disposals</span>
          </div>
          <p className="baseline">Before the final · {side.year}<br/><strong>{sum} / {games} games ≈ {(sum / games).toFixed(1)}</strong> disposals per game</p>
          {(kicks === null || handballs === null) && <p>— means the source left this field blank.</p>}
        </div>
        <div className="selection">
          <div className="kicker">Your 18 · disposals</div>
          <p aria-live="polite"><strong data-total>{total(players)}</strong> {difference ? `${difference > 0 ? '+' : ''}${difference} vs original 18` : 'Same total as original 18'}</p>
          <div className="cluster">
            <button type="button" onClick={() => setSwapping(!swapping)}>{swapping ? 'Cancel swap' : 'Swap position'}</button>
            <button type="button" className="secondary" disabled={!changed && !swapping} onClick={() => { setDrafts({ ...drafts, [index]: side.players }); choose(index); }}>Reset team</button>
          </div>
          <p role="status">{swapping ? `Pick a second player to swap with ${name}.` : 'Select a player on the oval or bench. Swaps use recorded disposals and keep the score fixed.'}</p>
        </div>
        <div className="match-leaders">
          <p className="kicker">Most disposals · All 23</p>
          {leaders.map((p) => <button type="button" key={p[1]} onClick={() => { setSwapping(false); setFocus(players.indexOf(p)); }}>{p[0]} <strong>{p[2]}</strong></button>)}
        </div>
        {side.club === 'Collingwood' && <a className="fan-link" href="https://chinmaygit8765.github.io/collingwood-fan-suite/">Collingwood Fan Suite ↗</a>}
      </div>
    </div>
    <details className="sheet-source">
      <summary>Team sheets and calculations</summary>
      <p>These historical records come from the SuperCoach VIA match, line-up and player files. The archive has unresolved source checks. The six rows show published positions, not player tracking. The last bench spot is the substitute.</p>
      <p>Team points = 6 × goals + behinds. Your 18 counts each selected player’s full-match disposals once. It excludes the five bench spots. The average uses earlier games that season with recorded disposals. Changes last until reload.</p>
      <a href={`https://en.wikipedia.org/wiki/${side.year}_AFL_Grand_Final#Teams`}>Check the {side.year} team sheet ↗</a>
    </details>
    {standalone && <blockquote id="origin">
      <p>“The numbers in here are theirs. The rest of us are just keeping the ledger.”</p>
      <a href="https://github.com/apur27/SuperCoach-VIA/blob/main/README.md#why-this-repo-exists">Why this repo exists · SuperCoach VIA ↗</a>
    </blockquote>}
  </section>;
}
