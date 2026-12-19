# Host the site on Vercel (quick guide)

The site is static HTML, JavaScript and JSON. It needs no server code, no database and no
environment variables at run time. The Content Security Policy is in a `<meta>` tag in each
page, so the host does not have to send security headers. Vercel serves the files as they are.

You **build the site on your own machine** and upload the finished folder. Vercel does not
build it: a Vercel build has no `var/` snapshot and no release, so it would publish the DEMO
data. This is the same rule as the GitHub Pages workflow: deploy the sealed `site/` bytes, do
not build again.

> CLAUDE.md "Serialize writes to main" still applies. A Vercel deploy does not commit anything.
> Deploy only a release that `scvia validate-release` passed.

## 1. Before you start

- A Vercel account and the Vercel CLI: `npm install -g vercel`, then `vercel login`.
- The local environment from `docs/operations.md` (`uv sync --locked`, `npm ci --prefix web`).
- **Check the Vercel limits for your plan** (files per deployment, deployment size, bandwidth,
  and whether your plan allows your use) on vercel.com/docs/limits. The full site is large:
  the 2026-12 release is about 91,000 files and 256 MB. If it is over a limit, use the
  GitHub Pages workflow instead, or ask before you remove content.

## 2. Build the site with base `/`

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

## 3. Deploy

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

## 5. Roll back

Each deploy is a new Vercel deployment. To roll back, promote an earlier deployment in the
Vercel dashboard, or deploy the sealed `site/` folder of the earlier release again. Snapshots
and releases under `var/` and `dist/` do not change.

## Demo-only deploy (no real data)

For a design preview, build the DEMO fixture and deploy that folder. Every page says DEMO.

```bash
(cd web && SCVIA_PUBLIC_BASE=/ npm run build)
cd web/dist && vercel deploy   # web/dist is rebuilt each time; it is not sealed
```
