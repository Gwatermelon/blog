import { saved, syncSaveButton } from './common.js';
import { fitsDuration, locate, matchArticle, matchPreview, normalize, prosePassages, suggestTag, termsFor } from './query.js';

const query = document.querySelector('#query');
const section = document.querySelector('#section');
const duration = document.querySelector('#duration');
const order = document.querySelector('#sort');
const favorites = document.querySelector('#only-saved');
const status = document.querySelector('#result-status');
const issue = document.querySelector('.index-issue');
const clear = document.querySelector('#clear-query');
const reset = document.querySelector('#reset');
const empty = document.querySelector('.empty');
const correction = empty.querySelector('.correction');
const suggestion = correction.querySelector('button');
const list = document.querySelector('.results');
const filters = document.querySelectorAll('[data-section]');
const records = [...list.children].map((row, index) => {
  const link = row.querySelector('h2 a');
  const desc = row.querySelector('p');
  const tagNames = row.dataset.tags.split('|');
  return {
    row, index, link, desc, button: row.querySelector('[data-save]'),
    key: row.dataset.key, section: row.dataset.channel,
    minutes: Number(row.dataset.minutes),
    heading: link.textContent, title: normalize(link.textContent),
    description: desc.textContent, summary: normalize(desc.textContent),
    tagNames, tags: tagNames.map(normalize),
    body: '', text: '', passages: []
  };
});

let state = 'idle';
let onlySaved = false;
let visible = records;
let timer;
let loading;

async function loadText() {
  state = 'loading';
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 8000);
  try {
    const response = await fetch('/index.json', { signal: controller.signal });
    if (!response.ok) throw new Error('Index unavailable');
    const data = await response.json();
    const byPath = new Map(data.map(item => [new URL(item.permalink, location.href).pathname, item.content]));
    if (!records.every(record => typeof byPath.get(record.key) === 'string')) throw new Error('Incomplete index');
    for (const record of records) {
      const content = byPath.get(record.key);
      record.passages = prosePassages(content);
      record.text = content.normalize('NFKC').trim().replace(/\s+/g, ' ');
      record.body = normalize(record.text);
    }
    state = 'ready';
  } catch {
    state = 'error';
  } finally {
    clearTimeout(timeout);
    render();
  }
}

function highlight(node, value, terms) {
  node.replaceChildren();
  if (!terms.length) {
    node.textContent = value;
    return;
  }
  // Use text nodes for both the article and the match. No query is parsed as HTML.
  const text = value.toLowerCase();
  let start = 0;
  while (start < text.length) {
    let index = -1;
    let length = 0;
    for (const term of terms) {
      const pos = locate(text, term, start);
      if (pos < 0 || (index >= 0 && pos >= index)) continue;
      index = pos;
      length = term.length;
    }
    if (index < 0) break;
    node.append(value.slice(start, index));
    const mark = document.createElement('mark');
    mark.textContent = value.slice(index, index + length);
    node.append(mark);
    start = index + length;
  }
  node.append(value.slice(start));
}

// WebKit limits repeated history writes. Keep a normal change synchronous,
// but collapse bursts of keyboard and filter events to the latest URL.
const recentWrites = [];
let urlTimer;
function updateURL() {
  clearTimeout(urlTimer);
  const params = new URLSearchParams();
  if (query.value.trim()) params.set('q', query.value.trim());
  if (section.value) params.set('section', section.value);
  if (duration.value) params.set('duration', duration.value);
  if (order.value) params.set('sort', order.value);
  if (onlySaved) params.set('saved', '1');
  const url = location.pathname + (params.size ? '?' + params : '');
  if (location.pathname + location.search === url) return;
  const now = performance.now();
  while (recentWrites.length && now - recentWrites[0] >= 1000) recentWrites.shift();
  if (recentWrites.length >= 8) {
    urlTimer = setTimeout(updateURL, Math.ceil(1000 - now + recentWrites[0]));
    return;
  }
  history.replaceState(null, '', url);
  recentWrites.push(now);
}

function render() {
  clearTimeout(timer);
  const terms = termsFor(query.value);
  const searching = terms.length > 0;
  if (searching && state === 'idle') loading = loadText();
  clear.hidden = !query.value;
  query.form.querySelector('kbd').hidden = !clear.hidden;
  issue.hidden = !searching || state !== 'error';
  const pending = searching && state === 'loading';
  if (!searching && order.value === 'newest') order.value = '';
  reset.hidden = !(searching || section.value || duration.value || order.value || onlySaved);
  favorites.setAttribute('aria-pressed', String(onlySaved));
  for (const filter of filters) filter.setAttribute('aria-pressed', String(section.value === filter.dataset.section));
  order.options[0].textContent = searching ? '按相关度' : '最新发布';
  order.options[1].hidden = !searching;

  const matches = [];
  const eligible = [];
  for (const record of records) {
    if (onlySaved && !saved.has(record.key)) continue;
    if (section.value && record.section !== section.value) continue;
    if (!fitsDuration(record.minutes, duration.value)) continue;
    eligible.push(record);
    const match = matchArticle(record, terms);
    if (match) matches.push({ record, ...match });
  }
  matches.sort((a, b) => {
    if (order.value === 'oldest') return b.record.index - a.record.index;
    if (order.value === 'shortest') return a.record.minutes - b.record.minutes || a.record.index - b.record.index;
    if (order.value === 'newest') return a.record.index - b.record.index;
    return b.score - a.score || a.record.index - b.record.index;
  });
  visible = matches.map(item => item.record);
  const focus = document.activeElement;
  const fragment = document.createDocumentFragment();
  for (const {record, offset} of matches) {
    syncSaveButton(record.button);
    highlight(record.link, record.heading, terms);
    record.desc.hidden = !searching;
    if (searching) {
      const { snippet, source } = matchPreview(record, terms, offset);
      highlight(record.desc, snippet, terms);
      if (source) {
        const hint = document.createElement('span');
        hint.className = 'hit-source';
        highlight(hint, source, terms);
        record.desc.prepend(hint);
      }
    }
    fragment.append(record.row);
  }
  list.replaceChildren(fragment);
  if (focus && list.contains(focus)) focus.focus({ preventScroll: true });
  else if (focus?.matches('[data-save]') && !focus.isConnected) favorites.focus({ preventScroll: true });
  list.hidden = !visible.length;
  document.querySelector('.col-labels').hidden = !visible.length;
  status.textContent = visible.length + ' 篇文章' + (pending ? ' · 正在检索正文…' : '');
  empty.hidden = pending || Boolean(visible.length);
  const shelfEmpty = onlySaved && !records.some(r => saved.has(r.key));
  empty.querySelector('h2').textContent = shelfEmpty ? '收藏夹还是空的' : '没找到匹配的文章';
  const alternative = !empty.hidden && searching ? suggestTag(query.value, eligible.flatMap(r => r.tagNames)) : '';
  correction.hidden = !alternative;
  suggestion.textContent = alternative;
  empty.querySelector('p').textContent = shelfEmpty ? '点文章旁的书签，即可在这里找到它。' :
    alternative ? '你想找的是这个词吗？' : '可以少用一个关键词，或换个常用术语。';
  empty.querySelector('.queries:not(.correction)').hidden = shelfEmpty || Boolean(alternative);
  updateURL();
}

function setQuery(value) {
  section.value = duration.value = order.value = '';
  onlySaved = false;
  query.value = value;
  render();
  query.focus();
}
for (const filter of filters) filter.addEventListener('click', () => {
  section.value = filter.dataset.section;
  render();
});
for (const dropdown of [section, duration, order]) dropdown.addEventListener('change', render);
for (const preset of document.querySelectorAll('[data-keyword]')) {
  preset.addEventListener('click', () => setQuery(preset.dataset.keyword));
}
suggestion.addEventListener('click', () => {
  query.value = suggestion.textContent;
  render();
  query.focus();
});
favorites.addEventListener('click', () => { onlySaved = !onlySaved; render(); });
document.addEventListener('shelfchange', () => { if (onlySaved) render(); });
reset.addEventListener('click', () => setQuery(''));
clear.addEventListener('click', () => { query.value = ''; render(); query.focus(); });
issue.querySelector('button').addEventListener('click', () => { state = 'idle'; render(); });
function queue(event) {
  if (event.isComposing) return;
  clearTimeout(timer);
  timer = setTimeout(render, 100);
}
query.addEventListener('input', queue);
query.addEventListener('compositionend', queue);
query.form.addEventListener('submit', async event => {
  event.preventDefault();
  const term = query.value;
  render();
  if (!term.trim()) return;
  if (state === 'loading') {
    await loading;
    if (term !== query.value || document.activeElement !== query) return;
  }
  if (visible.length) visible[0].link.click();
});
document.addEventListener('keydown', event => {
  if (event.isComposing || event.altKey || event.metaKey || event.ctrlKey) return;
  const inField = event.target === query;
  if (!inField && !event.target.matches('.result h2 a')) return;
  if (event.key === 'Escape') {
    event.preventDefault();
    if (inField) clear.click();
    else query.focus();
    return;
  }
  if (!['ArrowDown', 'ArrowUp'].includes(event.key)) return;
  event.preventDefault();
  if (inField) render();
  const current = visible.findIndex(record => record.link === event.target);
  const index = current + (event.key === 'ArrowDown' ? 1 : -1);
  if (index < 0) query.focus();
  else visible[index]?.link.focus();
});

const params = new URLSearchParams(location.search);
query.value = (params.get('q') || '').slice(0, query.maxLength);
for (const select of [section, duration, order]) {
  select.value = params.get(select.id) || '';
  if (select.selectedIndex < 0) select.selectedIndex = 0;
}
onlySaved = params.get('saved') === '1';
render();
if (params.has('focus')) query.focus();
