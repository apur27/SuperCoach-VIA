# Host the site on Vercel

The site is static HTML, JavaScript and JSON. The Content Security Policy is in a `<meta>` tag
in each page, so the host does not have to send security headers. One optional Node function,
`/api/mcp`, gives Claude read-only access to the same data (section 7).

Vercel **never builds** the site. A Vercel build has no `var/` snapshot and no release, so it
would publish the DEMO data. A GitHub Action (or your own machine) builds and seals the
release, and Vercel only receives the finished output. This is the same rule as the GitHub
Pages workflow: deploy the sealed `site/` bytes, do not build again.

> CLAUDE.md "Serialize writes to main" still applies. A Vercel deploy does not commit anything.
> Deploy only a release that `scvia validate-release` passed.

## 0. Automatic deploys on push (recommended)

`.github/workflows/vercel-deploy.yml` runs on every push to `main` and on manual dispatch
(production or preview). It runs `scripts/build_vercel_site.sh`, which does every step in
section 2 with the latest season's Season Lab (CPU, 20,000 runs), writes Vercel's Build
Output API folder `.vercel/output/` (`static/` is a byte copy of the sealed site, plus the
`/api/mcp` function), then runs `vercel deploy --prebuilt`.

One-time setup:

1. Create the Vercel project **without a Git connection** (`vercel link` in an empty folder,
   or "Import" then disconnect Git). If the project is connected to this repository, turn off
   its Git builds (Project Settings, Git, "Ignored Build Step": `exit 0`). Otherwise Vercel
   builds every push itself and publishes DEMO data.
2. Make a token (Account Settings, Tokens). Read the org and project IDs from
   `.vercel/project.json` after `vercel link`, or from Project Settings.
3. In GitHub (Settings, Secrets and variables, Actions) add the repository secrets
   `VERCEL_TOKEN`, `VERCEL_ORG_ID` and `VERCEL_PROJECT_ID`. The workflow stops with an error
   when one is missing. Never put the token in a file or an environment variable in the repo.
4. Push to `main`, or run the workflow from the Actions tab. The run summary shows the
   deployment URL, the MCP endpoint and the time of each build step.

Measured on 2026-12-19 (container, 4 CPU): the whole build took 2 min 23 s. Steps in seconds:
import 32, Season Lab 2, release 46, validate 6, web build 19, seal 18, validate again 14,
copy 2. The output was 91,554 files and 271 MB. Check this against the Vercel limits for your
plan (section 1) before the first deploy.

To build the same output by hand: `scripts/build_vercel_site.sh <new work dir>`, then
`vercel deploy --prebuilt` from the repository root.

## 1. Before you start

- A Vercel account and the Vercel CLI: `npm install -g vercel`, then `vercel login`.
- The local environment from `docs/operations.md` (`uv sync --locked`, `npm ci --prefix web`).
- **Check the Vercel limits for your plan** (files per deployment, deployment size, bandwidth,
  and whether your plan allows your use) on vercel.com/docs/limits. The full site is large:
  the 2026-12-19 build is 91,554 files and 271 MB. If it is over a limit, use the
  GitHub Pages workflow instead, or ask before you remove content.

## 2. Build the site with base `/` (manual)

Vercel serves a project at the root of its domain, so build with `SCVIA_PUBLIC_BASE=/`. The
release and the site must use the same base (article image URLs are fixed at release build).

```bash
export SCVIA_PUBLIC_BASE=/
uv run scvia import-legacy --source . --json
uv run scvia build-release --snapshot current --editorial off --json
uv run scvia validate-release --release <release_id> --json
RELEASE_DIR="$(realpath dist/releases/<release_id>)"
(cd web && SCVIA_RELEASE_DIR="$RELEASE_DIR/public" SCVIA_PUBLIC_BASE=/ npm run build)
test ! -e "$RELEASE_DIR/site" && cp -a web/dist "$RELEASE_DIR/site"
uv run scvia seal-site --release <release_id> --json
uv run scvia validate-release --release <release_id> --json
```

Add `--bundle`, `--predictions`, `--content-manifest` and `--season-lab` to `build-release`
as `docs/operations.md` and `docs/season-lab.md` describe. Do not change the folder after
`seal-site`.

Check it locally first:

```bash
node web/scripts/serve.mjs --dir "$RELEASE_DIR/site" --base / --port 4321
```

Open http://127.0.0.1:4321/ and check the home page, a player page and the data-status page.

## 3. Deploy (manual)

The Vercel CLI writes a `.vercel/` link folder into the folder you deploy from. So deploy
from a copy, never from the sealed `site/` itself. The first run asks you to link or create a
project. Choose no framework and no build command (the folder is already built).

```bash
DEPLOY_DIR="$(mktemp -d)/site"
cp -a "$RELEASE_DIR/site" "$DEPLOY_DIR"
diff -r "$RELEASE_DIR/site" "$DEPLOY_DIR" && echo "copy matches the sealed site"
cd "$DEPLOY_DIR"
vercel deploy            # preview URL: check it
vercel deploy --prod     # production, only after the preview is correct
```

Options change between CLI versions. If a prompt or flag is different, read
`vercel deploy --help`.

Do not add a `vercel.json` or any other file to the sealed `site/`: the seal covers every
byte there. The site works without one.

## 4. Check the deployment

- The home page shows the snapshot date, the data-status link and the audit warning.
- A player page with `?id=...` loads, and the game log opens.
- An unknown path shows the site's own "not found" page (`404.html`).
- The browser console shows no Content Security Policy errors.
- The MCP endpoint answers:
  `curl -s -X POST https://<your-domain>/api/mcp -H 'content-type: application/json' -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'`

## 5. Roll back

Each deploy is a new Vercel deployment. To roll back, promote an earlier deployment in the
Vercel dashboard, or deploy the sealed `site/` folder of the earlier release again. Snapshots
and releases under `var/` and `dist/` do not change.

## 6. Demo-only deploy (no real data)

For a design preview, build the DEMO fixture and deploy that folder. Every page says DEMO.

```bash
(cd web && SCVIA_PUBLIC_BASE=/ npm run build)
cd web/dist && vercel deploy   # web/dist is rebuilt each time; it is not sealed
```

## 7. MCP endpoint: connect Claude to the data

`web/mcp/` is a small read-only MCP server (no SDK, no dependencies). It reads the same
release JSON that the site serves, so it shows the same numbers. It has six tools:

| Tool | What it returns |
|---|---|
| `search_players` | Players that match a name or club, with their `player_key` |
| `get_player` | Profile, career totals and a summary per season |
| `get_player_games` | Each game in a season: date, round, opponent, result, score, stats |
| `list_teams` | All clubs and their seasons |
| `get_season_matches` | Every match in a season with scores |
| `get_season_lab` | Season Lab: ladder, odds, team ratings, player form, limits |

A blank source cell is `null` ("not recorded"), not zero. The server cannot write anything,
run a model or reach any other host.

**Remote (Vercel).** Each automatic deploy includes the endpoint at
`https://<your-domain>/api/mcp` (stateless Streamable HTTP, JSON responses). The function
reads the data from `VERCEL_PROJECT_PRODUCTION_URL`. Set the project environment variable
`SCVIA_DATA_ORIGIN` (for example `https://your-domain.example`) to use another origin.
To connect:

- Claude (web or desktop): Settings, Connectors, "Add custom connector", URL
  `https://<your-domain>/api/mcp`.
- Claude Code: `claude mcp add --transport http supercoach-via https://<your-domain>/api/mcp`

The endpoint is public and has no login, the same as the site. If it returns 401, Vercel
Deployment Protection is on for that URL: use the production domain, or turn protection off
for production.

**Local (stdio).** Point the server at a release's `public/` folder:

```bash
claude mcp add supercoach-via -- node "$PWD/web/mcp/stdio.mjs" "$RELEASE_DIR/public"
```

Then ask Claude, for example, "Compare Nick Daicos's round 1 and round 2 games in 2026" or
"Which clubs had the best percentage in the Season Lab ladder?".

Check it by hand:

```bash
echo '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' | node web/mcp/stdio.mjs "$RELEASE_DIR/public"
```
