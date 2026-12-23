/** rng.ts = rt_core.Mulberry: the draws below were printed by the Python side (u x5, normal, integers(37), categorical([.1,.2,.3,.4])) */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Mulberry } from '../src/rng.ts';

const R: Record<string, number[]> = {"0": [0.26642920868471265, 0.0003297457005828619, 0.2232720274478197, 0.1462021479383111, 0.46732782293111086, -0.9401090989683639, 24, 2], "7": [0.011704753153026104, 0.06195825757458806, 0.97690763277933, 0.6990287057124078, 0.5214452685322613, -0.9970049043337328, 8, 2], "1000": [0.7951949068810791, 0.8276879135519266, 0.6915161057841033, 0.8805752142798156, 0.017807392636314034, -0.3289375032899262, 4, 3], "123456": [0.38233304349705577, 0.7972629074938595, 0.9965302373748273, 0.16001168475486338, 0.20857197884470224, -0.7191337398875141, 22, 2]};

test('mulberry32 draws are identical to Python', () => {
  for (const [seed, v] of Object.entries(R)) {
    const g = new Mulberry(Number(seed)), got = [g.u(), g.u(), g.u(), g.u(), g.u(), g.normal(), g.integers(37), g.categorical([0.1, 0.2, 0.3, 0.4])];
    assert.deepEqual(got, v);
  }
});
