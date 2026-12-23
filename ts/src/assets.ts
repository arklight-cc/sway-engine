/** Constants exported from Python by scripts/ts_export_frontend.py (librosa's mel bank, STFT window, pYIN tables). */
import { readFileSync } from 'node:fs';

export interface FrontendConsts {
  sr: number;
  mel: number[][];          // [40][201]
  win: number[];            // [400] periodic Hann
  pyin: {
    min_period: number; max_period: number; nb: number; nbps: number; fmin: number;
    thresholds: number[]; beta_probs: number[]; freqs: number[]; logp_init: number; C: number;
    cnt: number[]; K: number[][]; LV: number[][];      // sparse log transition: for state j, predecessors K[j] with log prob LV[j]
  };
}

let cache: FrontendConsts | null = null;
export function frontendConsts(): FrontendConsts {
  cache ??= JSON.parse(readFileSync(new URL('../assets/frontend.json', import.meta.url), 'utf8')) as FrontendConsts;
  return cache;
}
