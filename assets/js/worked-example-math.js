// All masses are in percentage points. Never divide by a zero rejection
// probability (p = q), including at the endpoints of the slider.
export function binarySampling(draftA, targetA = 40) {
  const acceptedA = Math.min(targetA, draftA);
  const acceptedB = Math.min(100 - targetA, 100 - draftA);
  const rejected = 100 - acceptedA - acceptedB;
  const recoveredA = Math.max(0, targetA - draftA);
  return {
    acceptedA, acceptedB, rejected, recoveredA,
    correctedA: acceptedA + recoveredA,
    naiveA: acceptedA + rejected * targetA / 100
  };
}

// Rows and columns are 1-based. Zero denotes the shared prefix, omitted in the mask.
export function medusaNodes() {
  const parents = [0, 0, 1, 1, 1, 2, 2, 2];
  return ['It', 'I', 'is', "'", 'the', 'is', "'", 'the'].map((word, index) => {
    const id = index + 1;
    const visible = [];
    for (let i = id; i; i = parents[i - 1]) visible.unshift(i);
    return { id, word, visible };
  });
}

// The attention example takes exponentials as input to keep every weight easy to check.
export function attentionRow(third) {
  const weights = [1, 2, third, 1];
  const values = [[2, 0], [0, 2], [4, 2], [2, 4]];
  const peaks = [2, Math.max(third, 1)];
  const peak = Math.max(...peaks);
  const local = weights.map((w, i) => w / peaks[Math.floor(i / 2)]);
  const scaled = local.map((w, i) => w * peaks[Math.floor(i / 2)] / peak);
  const normalize = row => {
    const sum = row.reduce((a, b) => a + b);
    return row.map(w => w / sum);
  };
  const mix = row => values[0].map((_, column) =>
    row.reduce((sum, w, i) => sum + w * values[i][column], 0));
  const probabilities = normalize(scaled);
  return {
    probabilities, result: mix(probabilities), naive: mix(normalize(local)),
    scales: peaks.map(x => x / peak)
  };
}

export function allocateSlots(mode, factor) {
  const counts = [[4, 2, 1, 1], [0, 2, 3, 3]];
  const totals = counts[0].map((n, i) => n + counts[1][i]);
  const groups = mode === 'pooled' ? [totals] :
    mode === 'balanced' ? counts.map(() => totals.map(n => n / 2)) : counts;
  const capacity = Math.ceil(8 * factor / 4) * (mode === 'pooled' ? 2 : 1);
  let used = 0, dropped = 0, free = 0;
  const rows = groups.map(group => group.map(n => {
    const served = Math.min(n, capacity);
    used += served;
    dropped += n - served;
    free += capacity - served;
    return { used: served, dropped: n - served, free: capacity - served };
  }));
  return { rows, capacity, used, dropped, free };
}
