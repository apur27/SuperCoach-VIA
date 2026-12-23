# UI quality cases

What a reader must be able to do on the site, and the test that proves it. Add a case here before changing a page, watch its test fail, then change the page.

## Cases

| ID | A reader can | Test |
|---|---|---|
| Q01 | Type two letters on the home page, see current players first, and open one with the keyboard | `quality.spec.ts` Q01, `search.test.ts` |
| Q02 | See season leaders ranked by average, with the qualifying rule stated | `quality.spec.ts` Q02, `form.test.ts` |
| Q03 | Choose a statistic and see it game by game, with counts, and share that view | `quality.spec.ts` Q03, `form.test.ts` |
| Q04 | Add players on the Compare page without going elsewhere | `quality.spec.ts` Q04 |
| Q05 | Compare the latest season or careers, with the better average marked by symbol and text | `quality.spec.ts` Q05 |
| Q06 | Trust the "Scroll sideways" hint: it shows only when there is more to see | `quality.spec.ts` Q06 |
| Q07 | Read every main page without file names, checksums or code words, on a phone | `quality.spec.ts` Q07, `matches.test.ts`, `stat-label.test.ts` |
| Q08 | Read a season chart in time order, for up to four players | `charts.test.tsx` |
| Q09 | Trust totals: percentages are averaged, never summed | `stat-table.test.tsx` |
| Q10 | Tell results from forecasts: past counts say "not a forecast", and games without a record are never zero | `form.test.ts`, `quality.spec.ts` Q03 |
| Q11 | Change the season statistic with the keyboard, read one list at a time and open a player with that statistic on a phone | `quality.spec.ts` Q11 |
| Q12 | Select six historical sides, exchange a starter and a reserve, check the arithmetic and restore the original team | `quality.spec.ts` Q12 |

## Rules for new figures

- Averages divide by games with a recorded value, and the page can show that number.
- A season leader needs half the games of the busiest player, so extra finals do not decide the list.
- "How often" counts past games. It is not a probability for the next game.
- "28 to 41 in 21 of 23 games" drops the lowest and highest tenth of games, then counts the games that were really inside the range.

## Measuring

`web/scripts/ux-metrics.mjs` opens the main pages at phone (390 x 844) and desktop (1440 x 900) size and counts what a reader sees. It applies the same rules to any version of the site and has no pass mark.

```bash
cd web
node scripts/serve.mjs --dir dist --port 4600 &
node scripts/ux-metrics.mjs --base http://127.0.0.1:4600/ --player <key> --other <key> --out after.json
```

## Results, 23 December 2026

Same data (release `20261003T124334Z-08e8e0eb65d4`), same script, nine pages at two sizes. Two runs gave identical counts.

| Count over all 18 views | Before | After |
|---|---:|---:|
| Code words, file names and checksums a reader sees | 54 | 0 |
| Season charts with years out of order | 2 | 0 |
| "Scroll sideways" hints with nothing to scroll to | 3 | 0 |
| Table columns off the edge of the screen | 118 | 92 |
| Player and match links on the first screen | 16 | 24 |
| Stand-alone figures on the first screen | 12 | 27 |
| Pixels before the page title, desktop home | 307 | 239 |
| Pixels before the page title, phone home | 370 | 323 |

What did not improve:

- The phone match list is longer: 20.9 screens, up from 11.8. Six of its columns were off the edge before; none is now.
- The phone home page is longer: 6.1 screens, up from 4.7. It now holds six leader boards.
- Most of the 92 columns still off the edge are in the player tables, which show 23 statistics.
- Season Lab was not measured with data, because this release has none.
