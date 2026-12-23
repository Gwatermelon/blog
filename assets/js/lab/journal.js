import './common.js';

const options = document.querySelectorAll('[data-tokens]');

function cacheSize(elements, tokens) {
  const mib = elements * tokens * 2 / (1024 ** 2);
  return mib >= 1024 ? mib / 1024 + ' GiB' : mib + ' MiB';
}

for (const option of options) {
  option.addEventListener('click', () => {
    for (const item of options) item.setAttribute('aria-pressed', String(item === option));
    const tokens = Number(option.dataset.tokens) * 1024;
    document.querySelector('#mha').textContent = cacheSize(2 * 128 * 128, tokens);
    document.querySelector('#mla').textContent = cacheSize(512 + 64, tokens);
  });
}
