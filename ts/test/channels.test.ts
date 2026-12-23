/** toPose: the direction, unit and range of every output channel (docs/TRAINING.md, "Output channels") */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { toPose, type Models, type Row } from '../src/engine.ts';

const M = { NX: 14, k: { BROW_K: 1, BROW_NOY: false, BROW_LID: 0 } } as unknown as Models;
const row = (v: Record<number, number>, o: Partial<Row> = {}): Row => { const x = new Float32Array(14); x[5] = 1; for (const c in v) x[c] = v[c]!; return { i: 3, x, mo: 0, fr: 0, VW: 0, VF: 0, ...o }; };
const one = (r: Row) => toPose(M, [r])[0]!;

test('toPose: channels, directions and limits', () => {
  const a = one(row({ 0: 10, 1: 4, 2: -3, 3: 0.25, 4: -0.5, 5: 0.25, 7: 2, 8: 5, 9: 1, 10: 0.5 }, { mo: 1.4 }));
  assert.equal(a.t, 0.08);
  assert.deepEqual(a.pose.head, { yaw: 10, pitch: -4, roll: -3 });      // trained head pitch is + = up, the output + = down
  assert.deepEqual(a.pose.body, { yaw: 2, pitch: 5, roll: 1 });
  assert.deepEqual(a.pose.gaze, { x: 0.25, y: -0.5 });
  assert.deepEqual([a.pose.eyesClosed, a.pose.eyeSmile.left, a.pose.mouth, a.pose.mouthForm], [0.75, 0.3, 1, 0.5]);
  const up = one(row({ 11: 1.9, 12: 1.5 })).pose.brows, down = one(row({ 13: 1.45 })).pose.brows;
  assert.deepEqual(up.left, { y: 1, angle: 0, form: 0 }); assert.deepEqual(down.right, { y: -1, angle: -1, form: -1 });
  assert.equal(one(row({ 10: 0.2 }, { fr: 1 })).pose.mouthForm, -0.8);
});
