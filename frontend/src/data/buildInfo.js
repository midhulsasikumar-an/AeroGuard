/**
 * Build info for the status strip.
 *
 * Reads /build-info.json (written at build time by the Vite plugin in
 * vite.config.js) and formats the one-line demo provenance note:
 * "Static demo - build <hash> - data exported <date>".
 *
 * Real values only: if build-info.json is missing (e.g. `vite dev`),
 * nothing is shown.
 */

import { fetchWithBase } from './dataClient';

export async function buildInfoText() {
  try {
    const info = await fetchWithBase('build-info.json');
    if (!info || !info.git_hash || info.git_hash === 'unknown') {
      return null;
    }
    const dataDate = info.data_exported && info.data_exported !== 'unknown'
      ? info.data_exported
      : 'unknown date';
    return `Static demo - build ${info.git_hash} - data exported ${dataDate}`;
  } catch {
    return null;
  }
}
