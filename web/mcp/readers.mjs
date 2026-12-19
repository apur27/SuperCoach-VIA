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
