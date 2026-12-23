import { notify, readSet, toggleItem } from './common.js';

let completed = readSet('completed');

function reflectProgress() {
  for (const button of document.querySelectorAll('[data-finish]')) {
    const done = completed.has(button.dataset.finish);
    button.setAttribute('aria-pressed', String(done));
    button.querySelector('span').textContent = done ? '已读' : '标为已读';
    button.title = done ? '撤销已读' : '标为已读';
  }
  for (const step of document.querySelectorAll('[data-step]')) {
    step.classList.toggle('done', completed.has(step.dataset.step));
  }
  for (const panel of document.querySelectorAll('[data-path]')) {
    const steps = [...panel.querySelectorAll('[data-step]')];
    const count = steps.filter(step => completed.has(step.dataset.step)).length;
    const next = steps.find(step => !completed.has(step.dataset.step)) || steps[0];
    panel.querySelector('progress').value = count;
    panel.querySelector('[data-count]').textContent = '已读 ' + count + ' / ' + steps.length;
    const start = panel.querySelector('[data-start]');
    start.href = next.querySelector('h4 a').href;
    start.querySelector('span').textContent = count === steps.length ? '再读一遍' : count ? '继续阅读' : '从第一篇读起';
  }
}

reflectProgress();
document.addEventListener('click', event => {
  const button = event.target.closest('[data-finish]');
  if (!button) return;
  const persisted = toggleItem('completed', completed, button.dataset.finish);
  reflectProgress();
  if (!persisted) notify('浏览器限制了本地存储，进度仅在当前页面生效');
});
function reloadProgress() {
  completed = readSet('completed');
  reflectProgress();
}
window.addEventListener('storage', event => {
  if (event.key === 'gz-lab-completed' || event.key === null) reloadProgress();
});
window.addEventListener('pageshow', event => { if (event.persisted) reloadProgress(); });
