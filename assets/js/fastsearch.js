// PaperMod bundles this override with its existing Fuse dependency and preloads
// index.json. Read the current input when that request finishes, even if the
// user stopped typing before the index became available.
import { fuseOpts } from '@params';

const input = document.getElementById('searchInput');
const list = document.getElementById('searchResults');
const status = document.getElementById('search-status');
const retry = document.getElementById('search-retry');
const base = new URL(document.querySelector('link[rel="canonical"]').href);
const params = new URLSearchParams(location.search);
let index, timer, pending;
let composing = false;

// Hugo lowercases the keys of nested configuration tables.
const options = { threshold: 0.4, ignoreLocation: true, keys: ['title', 'permalink', 'summary', 'content'] };
for (const key of ['keys', 'threshold', 'ignoreLocation', 'distance', 'location', 'minMatchCharLength',
  'isCaseSensitive', 'shouldSort', 'findAllMatches', 'includeScore', 'includeMatches']) {
  const value = fuseOpts?.[key.toLowerCase()];
  if (value != null) options[key] = value;
}

function render() {
  clearTimeout(timer);
  if (composing) return;
  const query = input.value.trim();
  if (query) params.set('q', query);
  else params.delete('q');
  const search = params.size ? '?' + params : '';
  if (location.search !== search) history.replaceState(null, '', location.pathname + search);
  if (!index) return;
  const matches = query ? index.search(query, fuseOpts?.limit ? { limit: fuseOpts.limit } : undefined) : [];
  const fragment = document.createDocumentFragment();
  for (const { item } of matches) {
    const li = document.createElement('li');
    const link = document.createElement('a');
    const target = new URL(item.permalink, location.href);
    link.className = 'entry-link';
    link.href = target.origin === base.origin ? location.origin + target.pathname + target.search + target.hash : target.href;
    link.setAttribute('aria-label', item.title);
    li.append(item.title, link);
    fragment.append(li);
  }
  list.replaceChildren(fragment);
  status.textContent = !query ? '输入关键词即可搜索' :
    matches.length ? '找到 ' + matches.length + ' 条结果' : '没有找到结果，试试更短的关键词';
}

async function load() {
  retry.hidden = true;
  status.textContent = '正在加载索引…';
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 8000);
  try {
    const response = await fetch('../index.json', { signal: controller.signal });
    if (!response.ok) throw new Error('Index unavailable');
    const pages = await response.json();
    if (!Array.isArray(pages) || !pages.every(page =>
      typeof page?.title === 'string' && typeof page.permalink === 'string')) throw new Error('Invalid index');
    index = new Fuse(pages, options);
  } catch {
    retry.hidden = false;
    status.textContent = '暂时无法加载搜索索引';
  } finally {
    clearTimeout(timeout);
  }
  render();
}

input.disabled = false;
input.value = (params.get('q') || '').slice(0, input.maxLength);
input.focus({ preventScroll: true });
pending = load();
retry.addEventListener('click', () => {
  input.focus({ preventScroll: true });
  pending = load();
});

input.addEventListener('compositionstart', () => { composing = true; });
input.addEventListener('compositionend', () => { composing = false; render(); });
input.addEventListener('input', () => {
  clearTimeout(timer);
  if (!composing) timer = setTimeout(render, 120);
});

document.getElementById('searchbox').addEventListener('keydown', async event => {
  if (composing || event.isComposing || event.altKey || event.shiftKey || event.ctrlKey || event.metaKey) return;
  const { key, target } = event;
  if (target !== input && !target.matches('.entry-link')) return;
  if (key === 'Escape') {
    event.preventDefault();
    if (target === input) { input.value = ''; render(); }
    input.focus();
  } else if (target === input && (key === 'Enter' || key === 'ArrowDown')) {
    event.preventDefault();
    const value = input.value;
    if (!value.trim()) return;
    await pending;
    if (input.value !== value || document.activeElement !== input || composing) return;
    render();
    const first = list.querySelector('a');
    if (key === 'Enter') first?.click();
    else first?.focus();
  } else if (target !== input && key === 'ArrowRight') {
    event.preventDefault();
    target.click();
  } else if (target !== input && (key === 'ArrowDown' || key === 'ArrowUp')) {
    event.preventDefault();
    const li = target.parentElement;
    if (key === 'ArrowDown') li.nextElementSibling?.querySelector('a').focus();
    else (li.previousElementSibling?.querySelector('a') || input).focus();
  }
});
