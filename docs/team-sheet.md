# SuperCoach VIA | The archive comes first

[Open the six Grand Final teams](team-sheet.html) · [Read the original story](../README.md#why-this-repo-exists)

> The numbers in here are theirs. The rest of us are just keeping the ledger.

The original project started with friends arguing about football. Keep that question easy to answer. Who played better, against whom and when? Let a reader find a player, inspect the games behind an average and compare two careers. Keep the thanks to Cranbourne Junior Football Club and the families who taught the game in the author's own words.

## What changed

The home page keeps player search, the latest result, comparisons, rankings, forecast status, downloads and the author's story. Choose a statistic to change the top five in place. Open a player to carry the selected statistic into the game log. The full season leaders remain available under Hot form.

**Grand Final teams** is an optional page. The standalone HTML contains the same team selector, six line-ups, player records and calculations. It works offline with JavaScript. External references need a connection. The archive itself remains in the main app. The demo archive uses fictional records. The team sheets use a separate historical extract.

### Try a football question

1. Choose **2023 · Collingwood**. Select Nick Daicos in Followers.
2. Check the 17 kicks and 12 handballs. They give 29 disposals. His 653 recorded disposals in 21 earlier games that season give 31.095… per game, displayed as 31.1.
3. Select **Swap position** or **Swap** on a phone. Pick Tom Mitchell on the interchange bench.
4. The selected 18 now have 269 − 29 + 24 = **264 disposals**. Both players actually played. Collingwood still won 90–86.
5. Select **View opponent** to see Brisbane. Switch back to see the edited side. **Reset team** restores the current preset. Reloading clears every edit.

### What the numbers mean

| Final at the MCG | Club | Goals.behinds | Points | Named 18 disposals | All 23 disposals |
|---|---|---:|---:|---:|---:|
| 30 Sep 2023 | Collingwood | 12.18 | 90 | 269 | 340 |
| 30 Sep 2023 | Brisbane Lions | 13.8 | 86 | 263 | 308 |
| 28 Sep 2024 | Sydney | 9.6 | 60 | 244 | 305 |
| 28 Sep 2024 | Brisbane Lions | 18.12 | 120 | 327 | 385 |
| 27 Sep 2025 | Geelong | 11.9 | 75 | 277 | 319 |
| 27 Sep 2025 | Brisbane Lions | 18.14 | 122 | 291 | 361 |

- Match points equal six times goals plus behinds. The dot separates counts.
- A selected 18 total adds full-match disposals for the 18 names currently on the oval. A positional change within those 18 leaves the total unchanged. This is a sum of observations. It cannot predict how a different starting side would have played.
- Earlier games include earlier finals for that club in the same season. The denominator counts games with a disposal value. The calculation excludes the Grand Final. Rounding happens once for display.
- A dash means the individual field was blank in the CSV. The recorded total remains visible. The numbers are AFL statistics. There is no fantasy scoring, salary cap or eligibility model here.
- The rows represent listed positions. They do not track live rotations. The fifth reserve is the substitute. The three highest disposal counts cover the full squad. Equal totals keep team-sheet order.

### Sources and limits

The [six presets](../web/src/lib/grand-finals.ts) are a fixed extract. To check a record, select the **Grand Final** row by round in [matches](../data/matches/). The final row in a file may belong to another round. Match the club and date to [line-ups](../data/lineups/), then match the player and club on that date in [performance files](../data/player_data/). Confirm the jumper number. The archive stores Jordan de Goey under `goey_jordan`, Callum Ah Chee under `chee_callum` and Sam De Koning under `koning_sam`.

The [archive audit](../README.md#data-status) has unresolved historical cells. Agreement with the local records establishes reproducibility. It does not certify every source value.

- **2023** — [ABC team lists](https://www.abc.net.au/news/2023-09-30/afl-grand-final-collingwood-brisbane-how-to-watch-stream/102913766), [AFL selection report](https://www.afl.com.au/news/1043048/grand-final-teams-pies-ginnivan-call-big-lion-wont-start) and [final team sheet](https://en.wikipedia.org/wiki/2023_AFL_Grand_Final#Teams).
- **2024** — [AFL team announcement](https://www.afl.com.au/news/1230261/gf-teams-brisbane-lions-make-oscar-mcinerney-call-as-grand-final-teams-drop/amp) and [final team sheet](https://en.wikipedia.org/wiki/2024_AFL_Grand_Final#Teams). Use the final interchange and substitute list.
- **2025** — [AFL final teams](https://www.afl.com.au/news/1428533/mega-preview-cats-v-lions-stats-that-matter-who-wins-and-why/amp) and [final team sheet](https://en.wikipedia.org/wiki/2025_AFL_Grand_Final#Teams). The published final sheet puts Lachie Neale in the substitute slot.

## Ideas to test with readers

The following options build on the existing archive. They are not part of the current release.

| Question | Smallest useful change | Check |
|---|---|---|
| Why did these two sides differ? | Compare each line against the opponent and show the three largest disposal gaps. | Each line adds to the displayed 18 total. |
| Who could come off the bench? | Preview the change in the 18 total beside each possible replacement. | Compare the preview with the completed swap. |
| How unusual was this performance? | Open the previous five games from the team sheet. | Every date precedes the final. |
| Who stayed from one flag to the next? | Highlight returning Lions in 2024 and 2025 using stable player IDs. | Distinguish the Ashcroft brothers and handle jumper changes. |
| Can two friends settle a selection argument? | Share one line-up by URL. Show the changes from the original. | Reopen it offline and reject duplicate players. |
| How can the Fan Suite help? | Add a return link from its Collingwood form guide to the 2023 side. | Preserve the fan page's selected club. Check both directions. |
| Which selection risks matter in fantasy football? | Once licensed positions and prices exist, make a separate fantasy view that counts exposed starters by line. | Never infer fantasy eligibility from an AFL team sheet. |
| Can the archive tell the story behind a game? | Let the author attach a short memory to a match and link the exact box score. | Keep memories separate from measured facts. |

The current Collingwood view links to [Side by Side](https://chinmaygit8765.github.io/collingwood-fan-suite/) using the address in its README. The two projects keep their own data. No background feed or changes to that project are required.

### What the caption review added

Agent Reach retrieved English captions from two public team reveals. Times below come from the timed caption tracks. Automated captions can misspell names, so they inform interaction design only.

- [Hurl’s team reveal, 24:02](https://www.youtube.com/watch?v=BvjtQcLF9uQ&t=1442s) discusses changes to rookie exposure in a starting side. Keep an untouched preset and let the reader test a change.
- [The Phantom’s Lair, 00:27](https://www.youtube.com/watch?v=2KzmhQMgmVg&t=27s) describes late selection uncertainty. [At 17:21](https://www.youtube.com/watch?v=2KzmhQMgmVg&t=1041s) the conversation moves from bench choices to on-field structure. Keep the bench visible and name exactly who contributes to the selected total.

## Local checks

**Done and verified.** Both site paths built with a line-ending-corrected copy of the demo data. Chrome opened the HTML offline and the app at both paths. All six sides had the expected totals at 320, 390, 768, 1024 and 1440 pixels. The swap and reset worked. Keyboard search, the ranking selector and player navigation worked in the app. All seven original story blocks matched the README. Automated accessibility checks on the two main screens found no violations at 320 and 1440 pixels. The root build passed the size check.

**Done but not verified.** The Collingwood link uses the Fan Suite README address. Its live destination could not be confirmed. The historical audit remains open.

**Not done.** No deployment or changes to the Fan Suite. The full test suites did not pass. These are the failure summaries from the Windows checkout.

```text
npm test
Test Files  3 failed | 26 passed | 1 skipped (30)
Tests  4 failed | 243 passed | 2 skipped (249)

node ../../node_modules/vitest/vitest.mjs run tests/unit/contracts.test.ts tests/unit/data.test.ts tests/unit/release-tree.test.ts
Test Files  1 failed | 2 passed (3)
Tests  3 failed | 27 passed | 1 skipped (31)

node test-results/run.mjs --project=root quality.spec.ts purpose.spec.ts usability.spec.ts nojs.spec.ts layout.spec.ts routes.spec.ts
13 failed
110 passed (12.6m)
```

The second run used an isolated copy with LF line endings. The data and contract tests passed there. The release tests hit Windows symlink permissions and a missing local Astro executable in the copy. The browser run preceded the final layout. Nine tests timed out. The four layout and link failures prompted corrections. Targeted checks on the final build passed. The temporary check scripts live under the ignored test-results directory.
