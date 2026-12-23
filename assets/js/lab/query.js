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
    // Within a shared tag, rank an article that explains it in the summary
    // above a more recent article that only refers to it in passing.
    else if (tag) score += tag + (summary ? 5 : 0);
    else if (summary) score += 20;
    else if (locate(record.body, term) < 0) return null;
    else score += 5;
    if (titleAt < 0 && !summary && offset < 0) offset = locate(record.body, term);
  }
  if (terms.length > 1 && record.title.includes(terms.join(' '))) score += 25;
  return { score, offset };
}

// Slice after separating the prose. Slicing TeX first can expose half a
// fraction, an unmatched dollar sign or the middle of a matrix in the results.
export function prosePassages(content) {
  return content
    .replace(/\$\$[\s\S]*?\$\$/g, '\n')
    .replace(/\$([^$]+)\$/g, (_, math) =>
      /^[\p{L}\d., +-]{1,20}$/u.test(math.trim()) ? math.trim() : '…')
    .split(/[\r\n]+|(?<=[。！？；])/)
    .map(s => s.replace(/^…\s*[，：、]\s*/, ''))
    .map(s => s.trim().replace(/\s+/g, ' '))
    .filter(s => s && !/\\[a-zA-Z]+|\$|[_^]\{|&#?\w+;/.test(s))
    .map(text => ({ text, lower: normalize(text) }));
}

export function matchPreview(record, terms, offset) {
  const wanted = terms.filter(term => locate(record.title, term) < 0);
  let snippet = record.description;
  if (offset >= 0) {
    let best = 0;
    for (const {text, lower} of record.passages) {
      const hits = wanted.map(term => locate(lower, term)).filter(i => i >= 0);
      if (!hits.length) continue;
      const first = Math.min(...hits);
      let start = text.length <= 115 ? 0 : Math.max(0, first - 30);
      if (start && /[a-z0-9]/i.test(text[start - 1]) && /[a-z0-9]/i.test(text[start])) {
        const boundary = text.slice(start, first).search(/\s/);
        if (boundary >= 0) start += boundary + 1;
      }
      const end = start + 115;
      const score = hits.filter(i => i < end).length * 10 +
        (/[。！？]$/.test(text) ? 3 : 0) + (text.length <= 115 ? 2 : 0) -
        (text.includes('…') ? 2 : 0) - (/https?:\/\/|[={}]/.test(text) ? 3 : 0);
      if (score <= best) continue;
      best = score;
      snippet = (start ? '…' : '') + text.slice(start, end).trim() + (end < text.length ? '…' : '');
    }
  }
  // A tag may not occur anywhere in the title or the prose. Keep it visible,
  // and account for literal hits inside code or math without injecting markup.
  const tags = new Set();
  const notes = [];
  const shown = normalize(snippet);
  for (const term of wanted) {
    if (locate(shown, term) >= 0) continue;
    let i = record.tags.indexOf(term);
    if (i < 0) i = record.tags.findIndex(tag => locate(tag, term) >= 0);
    if (i >= 0) tags.add(record.tagNames[i]);
    else {
      const at = locate(record.body, term);
      if (at >= 0) notes.push(record.text.slice(at, at + term.length));
      else if (locate(record.summary, term) >= 0) notes.push(term);
    }
  }
  const sources = [];
  if (tags.size) sources.push('标签 · ' + [...tags].join('、'));
  if (notes.length) sources.push('另含 · ' + notes.join('、'));
  return { snippet, source: sources.join('　') };
}

// For a zero-result search only. Limit corrections to one edit (including
// adjacent swaps) and never cross a model version or guess a short acronym.
function oneEdit(a, b) {
  if (a.length > b.length) return oneEdit(b, a);
  if (b.length - a.length > 1) return false;
  let i = 0;
  while (i < a.length && a[i] === b[i]) i++;
  if (a.length < b.length) return a.slice(i) === b.slice(i + 1);
  return a.slice(i + 1) === b.slice(i + 1) ||
    (a[i + 1] === b[i] && a[i] === b[i + 1] && a.slice(i + 2) === b.slice(i + 2));
}

export function suggestTag(query, tags) {
  const compact = text => normalize(text).replace(/[-_ .]/g, '');
  const typed = compact(query);
  if (!/^[a-z][a-z0-9]{4,39}$/.test(typed)) return '';
  const digits = typed.replace(/\D/g, '');
  const candidates = new Map();
  for (const tag of tags) {
    for (const word of [tag, ...tag.split(/\s+/)]) {
      const key = compact(word);
      if (key === typed) return word;
      if (!/^[a-z]{4,}/.test(key) || key.replace(/\D/g, '') !== digits) continue;
      if (oneEdit(typed, key)) candidates.set(key, word);
    }
  }
  return candidates.size === 1 ? candidates.values().next().value : '';
}

export function fitsDuration(minutes, duration) {
  if (duration === 'short') return minutes <= 5;
  if (duration === 'medium') return minutes > 5 && minutes <= 10;
  if (duration === 'long') return minutes > 10;
  return true;
}
