// Exact term matching avoids fuzzy false positives for short model acronyms.
// Keep matching independent of the DOM so it is easy to test against new terms.
export function normalize(value) {
  return value.normalize('NFKC').toLowerCase().trim().replace(/\s+/g, ' ');
}

export function termsFor(text) {
  return [...new Set(normalize(text).split(' ').filter(Boolean))];
}

export function locate(text, term, start = 0) {
  if (!/^[a-z]{1,3}$/.test(term)) return text.indexOf(term, start);
  let i = start - 1;
  while ((i = text.indexOf(term, i + 1)) !== -1) {
    const before = text[i - 1] || '';
    const after = text[i + term.length] || '';
    if (!/[a-z]/.test(before + after)) return i;
  }
  return -1;
}

export function matchArticle(record, terms) {
  let score = 0;
  let offset = -1;
  for (const term of terms) {
    const titleAt = locate(record.title, term);
    const tag = record.tags.includes(term) ? 45 : record.tags.some(t => locate(t, term) >= 0) ? 30 : 0;
    const summary = locate(record.summary, term) >= 0;
    if (record.title === term) score += 150;
    else if (titleAt === 0) score += 110;
    else if (titleAt > 0) score += 85;
    else if (tag) score += tag;
    else if (summary) score += 20;
    else if (locate(record.body, term) < 0) return null;
    else score += 5;
    if (titleAt < 0 && !summary && offset < 0) offset = locate(record.body, term);
  }
  if (terms.length > 1 && record.title.includes(terms.join(' '))) score += 25;
  return { score, offset };
}

export function fitsDuration(minutes, duration) {
  if (duration === 'short') return minutes <= 5;
  if (duration === 'medium') return minutes > 5 && minutes <= 10;
  if (duration === 'long') return minutes > 10;
  return true;
}
