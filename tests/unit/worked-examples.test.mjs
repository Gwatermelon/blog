import { test } from 'node:test';
import assert from 'node:assert/strict';
import { attentionRow, allocateSlots } from '../../assets/js/worked-example-math.js';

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
