import { useEffect, useId, useRef, useState } from 'react';
import type { PlayerIndexEntry } from '../../lib/contracts';
import { eraLabel, suggestPlayers } from '../../lib/search';
import { useResource } from './runtime';

const LIMIT = 8;

/** Search box with suggestions. The player directory loads only when the reader starts to use the box. */
export function PlayerPicker({ id, label, name, hint, disabled = false, onPick }: { id: string; label: string; name?: string; hint?: string; disabled?: boolean; onPick: (p: PlayerIndexEntry) => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [q, setQ] = useState('');
  const [used, setUsed] = useState(false);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const listId = useId();
  const index = useResource('player_index', used ? 'players/index.json' : null);
  // Text typed before the script was ready is kept.
  useEffect(() => { if (input.current?.value) { setQ(input.current.value); setUsed(true); } }, []);
  const typed = q.trim().length >= 2;
  const hits = index.state.status === 'success' ? suggestPlayers(index.state.data.players, q, LIMIT) : [];
  const show = open && typed && hits.length > 0;
  const pick = (p: PlayerIndexEntry) => {
    setOpen(false);
    setActive(-1);
    setQ('');
    onPick(p);
  };
  const onKey = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Escape') { setOpen(false); setActive(-1); return; }
    if (!show) return;
    const hit = hits[active];
    if (e.key === 'ArrowDown') { e.preventDefault(); setActive((a) => Math.min(a + 1, hits.length - 1)); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); setActive((a) => Math.max(a - 1, 0)); }
    else if (e.key === 'Enter' && hit) { e.preventDefault(); pick(hit); }
  };
  const message = !typed ? '' : index.state.status === 'loading' ? 'Loading the player list…' : index.state.status === 'error' ? 'The player list could not load. Try the Players page.' : index.state.status === 'success' ? (hits.length ? `${hits.length} ${hits.length === 1 ? 'suggestion' : 'suggestions'}` : 'No player matches. Check the spelling.') : '';
  return (
    <div className="field picker" onBlur={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setOpen(false); }}>
      <label htmlFor={id}>{label}</label>
      <input
        ref={input} id={id} name={name} type="search" role="combobox" aria-autocomplete="list" aria-expanded={show} aria-controls={listId}
        aria-activedescendant={show && active >= 0 ? `${listId}-${active}` : undefined} placeholder="Player name" maxLength={60} autoComplete="off"
        value={q} disabled={disabled} onFocus={() => { setUsed(true); setOpen(true); }} onKeyDown={onKey}
        onChange={(e) => { setQ(e.target.value); setUsed(true); setOpen(true); setActive(-1); }}
      />
      <ul className="combo-results picker-list" role="listbox" id={listId} aria-label="Suggested players" hidden={!show}>
        {show ? hits.map((p, i) => (
          <li key={p.id} id={`${listId}-${i}`} role="option" aria-selected={i === active} onMouseDown={(e) => e.preventDefault()} onClick={() => pick(p)}>
            <div className="option-body"><span className="name">{p.name}</span><span className="muted">{p.clubs.at(-1) ?? 'club unknown'}, {eraLabel(p)}</span><span className="muted tabular">{p.games} games</span></div>
          </li>
        )) : null}
      </ul>
      <p className="picker-status muted" role="status">{message && !show ? message : <><span className="visually-hidden">{message}</span>{show ? '' : hint}</>}</p>
    </div>
  );
}
