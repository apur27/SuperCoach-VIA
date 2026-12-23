import { withBase } from '../lib/ids';
import { PlayerPicker } from './common/PlayerPicker';

/** Home page search. A suggestion opens the player; without a suggestion (or JavaScript) the form opens the Players page. */
export default function QuickSearch({ base }: { base: string }) {
  return (
    <form className="controls" method="get" action={withBase(base, 'players/')} role="search" aria-label="Quick player search">
      <svg aria-hidden="true" viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="2">
        <circle cx="10" cy="10" r="7" /><path d="m15 15 6 6" />
      </svg>
      <PlayerPicker id="quick-q" name="q" label="Find a player" onPick={(p) => window.location.assign(withBase(base, `player/?id=${p.key}`))} />
      <button type="submit">Search<span className="visually-hidden"> players</span></button>
    </form>
  );
}
