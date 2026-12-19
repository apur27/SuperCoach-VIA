// Vercel Node function entry (Build Output API). release.json is written next to this
// file at build time. Data is read from the site itself, never from the request's Host.
import { readFileSync } from 'node:fs';
import { createHttpHandler } from './http.mjs';
import { originReader } from './readers.mjs';

const { release_id: releaseId } = JSON.parse(readFileSync(new URL('./release.json', import.meta.url), 'utf8'));
const host = process.env.SCVIA_DATA_ORIGIN || process.env.VERCEL_PROJECT_PRODUCTION_URL || process.env.VERCEL_URL;
const origin = /^https?:\/\//.test(host ?? '') ? host : `https://${host}`;

export default createHttpHandler(originReader(origin, releaseId));
