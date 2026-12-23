# Host the MCP endpoint on Vercel

The site and the MCP endpoint have different hosts:

| Part | Host | How it is published |
|---|---|---|
| Site (HTML, JavaScript, release JSON) | GitHub Pages | By hand, from a sealed release: [pages-preview.md](pages-preview.md) |
| `/api/mcp` (read-only access for Claude) | Vercel Hobby | `.github/workflows/vercel-deploy.yml`, when the endpoint code changes |

The full site does not go to Vercel. The 2026-12-19 build is 91,554 files and 271 MB. The
[Vercel limits](https://vercel.com/docs/limits) for a CLI upload on Hobby are 15,000 files and
100 MB. GitHub Pages permits a published site of up to 1 GB.

## How the endpoint finds the data

The function holds no data. It reads the release ID from the home page of the live site
(`<meta name="scvia-release">`), then reads that release's JSON from the same site. It checks
the home page again after five minutes. So a new Pages release needs no Vercel deploy, and the
endpoint shows the same numbers as the site.

The default site is `https://apur27.github.io/SuperCoach-VIA`. To use another deployed site,
set the Vercel project environment variable `SCVIA_DATA_ORIGIN` to its base URL.

## One-time setup

1. Install the CLI and log in: `npm install -g vercel`, then `vercel login`.
2. Create the project **without a Git connection**. From the repository root, run
   `vercel link` and create the project `supercoach-via`. If it asks to connect the Git
   repository, answer no. If the project is already connected, set Project Settings, Git,
   "Ignored Build Step" to `exit 0`. Otherwise Vercel builds each push itself.
3. Make a token (Account Settings, Tokens). Read the org and project IDs from
   `.vercel/project.json`. Git ignores this folder.
4. In GitHub (Settings, Secrets and variables, Actions) add the repository secrets
   `VERCEL_TOKEN`, `VERCEL_ORG_ID` and `VERCEL_PROJECT_ID`. The workflow stops with an error
   when one is missing. Never put the token in a file in the repository.

## Deploy

The workflow runs on a push to `main` that changes `web/mcp/`, the build script or the
workflow. You can also run it from the Actions tab (production or preview). To deploy by hand:

```bash
scripts/build_vercel_mcp.sh        # writes .vercel/output: one function, six small files
vercel deploy --prebuilt           # preview
vercel deploy --prebuilt --prod    # production
```

Check it:

```bash
curl -s -X POST https://<your-domain>/api/mcp -H 'content-type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

The endpoint is public and has no login, the same as the site. If it returns 401, Vercel
Deployment Protection is on for that URL: use the production domain, or turn protection off
for production. To roll back, promote an earlier deployment in the Vercel dashboard.

## Connect Claude to the data

`web/mcp/` is a small read-only MCP server (no SDK, no dependencies). It has six tools:

| Tool | What it returns |
|---|---|
| `search_players` | Players that match a name or club, with their `player_key` |
| `get_player` | Profile, career totals and a summary per season |
| `get_player_games` | Each game in a season: date, round, opponent, result, score, stats |
| `list_teams` | All clubs and their seasons |
| `get_season_matches` | Every match in a season with scores |
| `get_season_lab` | Season Lab: ladder, odds, team ratings, player form, limits |

A blank source cell is `null` ("not recorded"), not zero. `get_season_lab` returns an error
when the live release has no Season Lab. The server cannot write anything or run a model.

- Claude (web or desktop): Settings, Connectors, "Add custom connector", URL
  `https://<your-domain>/api/mcp`.
- Claude Code: `claude mcp add --transport http supercoach-via https://<your-domain>/api/mcp`

**Local (stdio).** Point the server at a release's `public/` folder:

```bash
claude mcp add supercoach-via -- node "$PWD/web/mcp/stdio.mjs" "$RELEASE_DIR/public"
```

Then ask Claude, for example, "Compare Nick Daicos's round 1 and round 2 games in 2026".
