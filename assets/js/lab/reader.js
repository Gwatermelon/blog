import { notify, read, saved, write } from './common.js';
import { headingLabel } from '../heading-label.js';
import './progress.js';

const article = document.querySelector('.reader');
const body = article.querySelector('.post-content');
const toc = article.querySelector('.toc');
const back = document.querySelector('[data-back]');
const id = article.dataset.article;
const canonical = document.querySelector('link[rel="canonical"]').href;
const siteOrigin = new URL(canonical).origin;
const context = new URLSearchParams(location.search).get('path');
const routes = [...article.querySelectorAll('[data-context]')];
const route = routes.find(item => item.dataset.context === context);
if (route) {
  for (const item of routes) item.hidden = item !== route;
  back.href = route.querySelector('.route-home').href;
  back.querySelector('span').textContent = route.dataset.name;
} else if (document.referrer) {
  // Carry search filters back to the index without following external referrers.
  const ref = new URL(document.referrer);
  if (ref.origin === location.origin && ref.pathname === '/lab/catalog/') back.href = ref.href;
  if (ref.origin === location.origin && ref.pathname === '/lab/journal/') {
    back.href = ref.pathname;
    back.querySelector('span').textContent = '最新手记';
  }
}

// Keep paths between existing article references within the preview.
for (const link of body.querySelectorAll('a[href]')) {
  const url = new URL(link.href);
  if (url.origin !== location.origin && url.origin !== siteOrigin) continue;
  if (/^\/(ai-fundamentals|posts|papers|model-inference|math|leetcode)\/[^/]+\/$/.test(url.pathname)) {
    link.dataset.originalHref = link.getAttribute('href');
    link.href = '/lab/read' + url.pathname + url.search + url.hash;
  }
}

if (toc) {
  const wide = matchMedia(toc.dataset.sidebar);
  const summary = toc.querySelector('summary');
  toc.addEventListener('click', event => {
    const link = event.target.closest('a');
    if (!link || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    if (!wide.matches) toc.open = false;
    const target = document.getElementById(decodeURIComponent(link.hash.slice(1)));
    if (target) {
      target.tabIndex = -1;
      target.focus({ preventScroll: true });
    }
  });
  document.addEventListener('keydown', event => {
    if (event.key !== 'Escape' || wide.matches || !toc.open) return;
    toc.open = false;
    summary.focus();
  });
  document.addEventListener('click', event => {
    if (toc.open && !wide.matches && !toc.contains(event.target)) toc.open = false;
  });
  toc.addEventListener('toggle', () => {
    if (!toc.open || wide.matches) return;
    const inner = toc.querySelector('.inner');
    const link = inner.querySelector('.is-active');
    if (link) inner.scrollTop += link.getBoundingClientRect().top - inner.getBoundingClientRect().top - 60;
  });
}

const sizeButtons = [...article.querySelectorAll('[data-size]')];
let size = Number(read('type-size', '0'));
function resizeText(value) {
  size = Number.isInteger(value) ? Math.max(-2, Math.min(4, value)) : 0;
  body.style.setProperty('--adjust', size + 'px');
  for (const button of sizeButtons) {
    button.disabled = Number(button.dataset.size) > 0 ? size === 4 : size === -2;
  }
}
resizeText(size);
for (const button of sizeButtons) {
  button.addEventListener('click', () => {
    resizeText(size + Number(button.dataset.size));
    write('type-size', String(size));
    notify('正文字号 ' + getComputedStyle(body).fontSize);
  });
}

async function copy(text, message) {
  try {
    await navigator.clipboard.writeText(text);
    notify(message);
  } catch {
    window.prompt('浏览器限制了剪贴板访问，请手动复制', text);
  }
}
document.getElementById('copy-link').addEventListener('click', () => copy(canonical, '已复制原文链接'));
for (const code of body.querySelectorAll('pre > code')) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'copy-source';
  button.textContent = '复制代码';
  button.addEventListener('click', () => copy(code.textContent, '已复制代码'));
  code.parentElement.append(button);
}

// A bookmarked article can offer a return point. Never force a jump on load.
const resume = document.querySelector('.resume');
const positionKey = 'position:' + id;
function restorePoint() {
  const hash = read(positionKey, '');
  const section = hash && toc && [...toc.querySelectorAll('a')].find(a => a.hash === hash);
  resume.hidden = !saved.has(id) || !section || Boolean(location.hash);
  if (!resume.hidden) {
    resume.href = section.hash;
    headingLabel(resume, section, '继续阅读 · ', ' ↓');
  }
}
function rememberPoint() {
  if (!saved.has(id) || !toc || body.getBoundingClientRect().top > 0) return;
  const active = toc.querySelector('[aria-current="location"]');
  if (active) write(positionKey, active.hash);
}
restorePoint();
document.addEventListener('shelfchange', () => {
  if (!saved.has(id)) resume.hidden = true;
  else rememberPoint();
});
window.addEventListener('pagehide', rememberPoint);
document.addEventListener('visibilitychange', () => {
  if (document.hidden) rememberPoint();
});

const viewer = document.querySelector('#image-view');
if (viewer && typeof viewer.showModal === 'function') {
  const images = [...body.querySelectorAll('img')].filter(img => !img.closest('a'));
  const pane = viewer.querySelector('.image-pane');
  const zoom = viewer.querySelector('[data-zoom]');
  const close = viewer.querySelector('[data-close]');
  const counter = viewer.querySelector('[data-counter]');
  const caption = viewer.querySelector('.image-caption');
  const prev = viewer.querySelector('[data-prev]');
  const next = viewer.querySelector('[data-next]');
  prev.hidden = next.hidden = images.length < 2;
  let index = 0;
  function setZoom(full) {
    pane.classList.toggle('natural', full);
    zoom.textContent = full ? '适应窗口' : '原始大小';
    pane.scrollTo(0, 0);
  }
  function showImage(position) {
    index = (position + images.length) % images.length;
    const img = images[index];
    const image = new Image();
    image.alt = img.alt;
    image.onerror = () => {
      if (image.parentElement !== pane) return;
      if (img.complete && img.naturalWidth && img.currentSrc !== image.src) {
        image.src = img.currentSrc;
        caption.textContent = '原图加载失败，当前显示预览图。' + img.alt;
      } else {
        image.remove();
        caption.textContent = '插图加载失败。' + img.alt;
      }
    };
    image.src = img.src;
    pane.replaceChildren(image);
    counter.textContent = (index + 1) + ' / ' + images.length;
    caption.textContent = img.alt;
    caption.scrollTop = 0;
    setZoom(false);
  }
  prev.addEventListener('click', () => showImage(index - 1));
  next.addEventListener('click', () => showImage(index + 1));
  viewer.addEventListener('keydown', event => {
    // At native resolution the arrow keys pan the illustration instead.
    if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey ||
        images.length < 2 || pane.classList.contains('natural')) return;
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    showImage(index + (event.key === 'ArrowLeft' ? -1 : 1));
  });
  zoom.addEventListener('click', () => {
    setZoom(!pane.classList.contains('natural'));
    if (pane.classList.contains('natural')) pane.focus({ preventScroll: true });
  });
  pane.addEventListener('click', () => setZoom(!pane.classList.contains('natural')));
  close.addEventListener('click', () => viewer.close());
  viewer.addEventListener('click', event => { if (event.target === viewer) viewer.close(); });
  viewer.addEventListener('close', () => { if (!viewer.open) pane.replaceChildren(); });
  for (const [position, img] of images.entries()) {
    img.tabIndex = 0;
    img.setAttribute('role', 'button');
    img.setAttribute('aria-haspopup', 'dialog');
    img.setAttribute('aria-label', '放大图片 ' + img.alt);
    const open = () => {
      showImage(position);
      viewer.showModal();
      close.focus();
    };
    img.addEventListener('click', open);
    img.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        open();
      }
    });
  }
}
