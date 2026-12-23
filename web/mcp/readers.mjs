// Ways to read a release's public JSON by relative path.
import { readFile } from 'node:fs/promises';
import { isAbsolute, relative, resolve } from 'node:path';

const SAFE = /^(?!\/)(?!.*(?:^|\/)\.\.(?:\/|$))[A-Za-z0-9._/-]+\.json$/;

/** Read from a local release folder (the release's public/ tree). */
export function fileReader(root) {
  const base = resolve(root);
  return async (path) => {
    const full = resolve(base, path);
    const rel = relative(base, full);
    if (!SAFE.test(path) || rel.startsWith('..') || isAbsolute(rel)) throw new Error(`unsafe path: ${path}`);
    return JSON.parse(await readFile(full, 'utf8'));
  };
}

/** Read from a deployed site: <origin>/data/<release_id>/<path>. */
export function originReader(origin, releaseId, fetchImpl = fetch) {
  const base = `${origin.replace(/\/+$/, '')}/data/${releaseId}/`;
  return async (path) => {
    if (!SAFE.test(path)) throw new Error(`unsafe path: ${path}`);
    const r = await fetchImpl(base + path);
    if (!r.ok) throw new Error(`HTTP ${r.status} for ${path}`);
    return r.json();
  };
}

const RELEASE_META = /<meta name="scvia-release" content="([A-Za-z0-9][A-Za-z0-9_.-]{0,159})"/;
const RELEASE_TTL_MS = 5 * 60_000;

/** Read the release that a live site serves now. Its home page names the release ID. */
export function siteReader(origin, fetchImpl = fetch, now = Date.now) {
  const site = origin.replace(/\/+$/, '');
  let current = { id: '', until: -Infinity };
  return async (path) => {
    if (now() >= current.until) {
      const r = await fetchImpl(`${site}/`);
      if (!r.ok) throw new Error(`HTTP ${r.status} for the site home page`);
      const id = RELEASE_META.exec(await r.text())?.[1];
      if (!id) throw new Error('the site home page names no release');
      current = { id, until: now() + RELEASE_TTL_MS };
    }
    return originReader(site, current.id, fetchImpl)(path);
  };
}
