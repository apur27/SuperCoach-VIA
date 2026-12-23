// Vercel Node function entry (Build Output API). The data comes from the live site, never
// from the request's Host. SCVIA_DATA_ORIGIN selects another deployed site.
import { createHttpHandler } from './http.mjs';
import { siteReader } from './readers.mjs';

export default createHttpHandler(siteReader(process.env.SCVIA_DATA_ORIGIN || 'https://apur27.github.io/SuperCoach-VIA'));
