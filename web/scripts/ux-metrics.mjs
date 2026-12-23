/* global innerHeight, innerWidth */
// Measures reader-facing quality of a running site. It changes nothing and has no pass mark.
// Usage: node scripts/ux-metrics.mjs --base http://127.0.0.1:4600/SuperCoach-VIA/ --player <key> [--other <key>] [--out f.json]
import { writeFileSync } from 'node:fs';
import { chromium } from '@playwright/test';

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => (a.startsWith('--') ? [...acc, [a.slice(2), all[i + 1]]] : acc), []));
const { base, player, other = player } = args;
const PAGES = [['home', '', 'main table:visible'], ['players', 'players/?q=daicos', '[role=option]'], ['player', `player/?id=${player}`, '[role=region][aria-label*="game log"]'], ['compare', `compare/?players=${player},${other}`, '.chart svg'], ['matches', 'matches/', 'main table:visible'], ['rankings', 'history/', 'main table .row-identity:visible'], ['predictions', 'predictions/', '[data-testid=set-status], main .board'], ['accuracy', 'accuracy/', 'main table:visible'], ['season-lab', 'lab/', 'main table:visible, [data-testid=lab-unavailable]']];
const VIEWS = [['phone', 390, 844], ['desktop', 1440, 900]];

/** Runs in the page. Counts only what a reader can see: closed disclosures and the footer are left out. */
function inspect() {
  const shown = (el) => el.checkVisibility({ visibilityProperty: true }) && el.getClientRects().length > 0;
  const text = [...document.querySelectorAll('main, .context, .banner')].filter((el) => !el.parentElement.closest('main, .context') && shown(el)).map((el) => el.innerText).join('\n');
  const internal = text.match(/\b[a-z0-9]+(?:_[a-z0-9]+)+\b|\b[\w./-]+\.(?:csv|json)\b|sha256:\w+|\b\d{8}T\d{6}Z\S*|pending-decision/g) ?? [];
  let hidden = 0;
  let idleHints = 0;
  for (const wrap of document.querySelectorAll('.table-wrap')) {
    if (!shown(wrap)) continue;
    const edge = wrap.getBoundingClientRect().right + 1;
    hidden += [...wrap.querySelectorAll('thead th')].filter((th) => shown(th) && th.getBoundingClientRect().right > edge).length;
    const hint = wrap.previousElementSibling;
    if (hint?.matches('.scroll-hint') && shown(hint) && wrap.scrollWidth <= wrap.clientWidth + 1) idleHints += 1;
  }
  const facts = [...document.querySelectorAll('main a[href*="player/?id"], main a[href*="match/?id"]')].filter((el) => shown(el) && el.getBoundingClientRect().bottom <= innerHeight).length;
  // Whole elements that are one number, whatever the markup: the same rule for any design.
  const numbers = [...document.querySelectorAll('main *')].filter((el) => el.childElementCount === 0 && !el.closest('svg, select, form') && /^[+-]?\d[\d.,]*%?$/.test(el.textContent.trim()) && shown(el) && !el.closest('.visually-hidden') && el.getBoundingClientRect().bottom <= innerHeight && el.getBoundingClientRect().right <= innerWidth).length;
  const years = [...document.querySelectorAll('.chart svg')].flatMap((svg) => {
    const xs = [...svg.parentElement.querySelectorAll('tbody th')].map((th) => th.textContent).filter((t) => /^\d{4}$/.test(t));
    return xs.filter((x, i) => i > 0 && Number(x) < Number(xs[i - 1]));
  });
  return { internal_words: internal.length, examples: [...new Set(internal)].slice(0, 6), hidden_columns: hidden, idle_scroll_hints: idleHints, links_first_screen: facts, numbers_first_screen: numbers, screens_long: +(document.documentElement.scrollHeight / innerHeight).toFixed(1), chart_order_breaks: years.length, content_starts_px: Math.round(document.querySelector('main h1').getBoundingClientRect().top) };
}

const browser = await chromium.launch();
const out = {};
for (const [view, width, height] of VIEWS) {
  for (const [name, path, ready] of PAGES) {
    const page = await browser.newPage({ viewport: { width, height } });
    await page.goto(base + path);
    await page.locator(ready).first().waitFor({ timeout: 30_000 }); // islands render after the network goes quiet
    await page.waitForTimeout(500);
    out[`${name}/${view}`] = await page.evaluate(inspect);
    await page.close();
  }
}
await browser.close();
const total = (key) => Object.values(out).reduce((n, r) => n + r[key], 0);
const report = { base, pages: out, totals: Object.fromEntries(['internal_words', 'hidden_columns', 'idle_scroll_hints', 'links_first_screen', 'numbers_first_screen', 'chart_order_breaks'].map((k) => [k, total(k)])) };
if (args.out) writeFileSync(args.out, `${JSON.stringify(report, null, 2)}\n`);
console.table(out);
console.log(report.totals);
