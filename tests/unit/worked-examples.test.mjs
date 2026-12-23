import { test } from 'node:test';
import assert from 'node:assert/strict';
import { attentionRow, allocateSlots, binarySampling } from '../../assets/js/worked-example-math.js';

test('the accepted and recovered masses reproduce the target for every binary distribution on a 1% grid', () => {
  for (let p = 0; p <= 100; p++) {
    for (let q = 0; q <= 100; q++) {
      const b = binarySampling(q, p);
      assert.equal(b.correctedA, p);
      assert.equal(b.acceptedB + b.rejected - b.recoveredA, 100 - p);
      assert.equal(b.rejected, Math.abs(p - q));
      assert.equal(b.naiveA === p, p === q || p === 0 || p === 100);
    }
  }
  assert.equal(binarySampling(70).naiveA, 52);
  assert.equal(binarySampling(20).naiveA, 28);
});

test('the block calculation matches the full row for all controls, including equal block maxima', () => {
  for (const t of [1, 2, 4, 8, 16]) {
    const { probabilities, result, naive, scales } = attentionRow(t);
    assert.deepEqual(probabilities, [1, 2, t, 1].map(w => w / (4 + t)));
    assert.ok(Math.abs(result[0] - (4 + 4 * t) / (4 + t)) < 1e-12);
    assert.ok(Math.abs(result[1] - 2) < 1e-12);
    assert.equal(Math.max(...scales), 1);
    assert.equal(naive[0] === result[0], t === 2);
  }
  assert.deepEqual(attentionRow(4).result, [2.5, 2]);
  assert.deepEqual(attentionRow(4).scales, [0.5, 1]);
});

test('source-group capacity conserves both requests and slots', () => {
  const expected = [[12, 4, 4], [15, 1, 9], [16, 0, 16]];
  for (const [i, factor] of [1, 1.5, 2].entries()) {
    for (const mode of ['original', 'balanced', 'pooled']) {
      const { rows, capacity, used, dropped, free } = allocateSlots(mode, factor);
      assert.equal(used + dropped, 16);
      assert.equal(used + free, 16 * factor);
      assert.equal(rows.length * capacity, 4 * factor);
      if (mode === 'original') assert.deepEqual([used, dropped, free], expected[i]);
      else assert.equal(dropped, 0);
      for (const column of [0, 1, 2, 3]) {
        const demand = rows.reduce((sum, row) => sum + row[column].used + row[column].dropped, 0);
        assert.equal(demand, 4);
      }
    }
  }
});
