const root = document.documentElement;
const notice = document.querySelector('#notice');
let hideNotice;

export function notify(message) {
  clearTimeout(hideNotice);
  notice.textContent = message;
  hideNotice = setTimeout(() => { notice.textContent = ''; }, 2800);
}

export function read(key, fallback) {
  try {
    return localStorage.getItem('gz-lab-' + key) ?? fallback;
  } catch {
    return fallback;
  }
}

export function write(key, value) {
  try {
    localStorage.setItem('gz-lab-' + key, value);
    return true;
  } catch {
    return false;
  }
}

export function readSet(key) {
  try {
    const values = JSON.parse(read(key, '[]'));
    if (Array.isArray(values)) return new Set(values.filter(x => typeof x === 'string'));
  } catch {
    // Ignore malformed records, including records from older draft versions.
  }
  return new Set();
}

export function toggleItem(key, set, value) {
  if (set.has(value)) set.delete(value);
  else set.add(value);
  return write(key, JSON.stringify([...set]));
}

const theme = document.querySelector('#mode');
function reflectTheme() {
  theme.title = root.dataset.theme === 'dark' ? '切换到浅色' : '切换到深色';
  theme.setAttribute('aria-label', theme.title);
}
reflectTheme();
theme.addEventListener('click', () => {
  root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
  write('theme', root.dataset.theme);
  reflectTheme();
});

const search = document.querySelector('.nav-search');
if (!/Mac|iPhone|iPad/.test(navigator.platform)) search.querySelector('kbd').textContent = 'Ctrl K';
function focusSearch(event) {
  const field = document.querySelector('#query');
  if (!field) return;
  event.preventDefault();
  field.focus();
  field.select();
}
search.addEventListener('click', event => {
  if (!event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) focusSearch(event);
});
document.addEventListener('keydown', event => {
  if (event.isComposing || event.defaultPrevented || event.shiftKey || event.altKey || document.querySelector('dialog[open]')) return;
  const chord = (event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k';
  const slash = event.key === '/' && !event.ctrlKey && !event.metaKey &&
    !event.target.closest('input, textarea, select, [contenteditable]');
  if (!chord && !slash) return;
  event.preventDefault();
  if (root.dataset.view === 'catalog') focusSearch(event);
  else location.assign(search.href);
});

export let saved = readSet('saved');
const savedLink = document.querySelector('.saved-link');
export function syncSaveButton(button) {
  const active = saved.has(button.dataset.save);
  button.setAttribute('aria-pressed', String(active));
  button.title = active ? '取消收藏' : '收藏';
}
function reflectSaved() {
  savedLink.classList.toggle('has-saved', saved.size > 0);
  for (const button of document.querySelectorAll('[data-save]')) syncSaveButton(button);
  document.dispatchEvent(new Event('shelfchange'));
}
reflectSaved();
document.addEventListener('click', event => {
  const button = event.target.closest('[data-save]');
  if (!button) return;
  const persisted = toggleItem('saved', saved, button.dataset.save);
  reflectSaved();
  if (!persisted) notify('浏览器限制了本地存储，本次收藏操作仅在当前页面生效');
  else notify(saved.has(button.dataset.save) ? '已收藏到本机' : '已取消收藏');
});
window.addEventListener('storage', event => {
  if (event.key === 'gz-lab-saved' || event.key === null) {
    saved = readSet('saved');
    reflectSaved();
  }
});
window.addEventListener('pageshow', event => {
  if (event.persisted) {
    saved = readSet('saved');
    reflectSaved();
  }
});
