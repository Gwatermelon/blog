import './progress.js';

const picker = document.querySelector('.route-picker');
const compact = matchMedia('(max-width: 850px)');
const links = [...picker.querySelectorAll('[data-route]')];
const panels = [...document.querySelectorAll('[data-path]')];

function showPath(focus = false) {
  const active = links.find(link => link.hash === location.hash) || links[0];
  for (const link of links) {
    if (link === active) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
  const current = panels.find(p => p.dataset.path === active.dataset.route);
  for (const panel of panels) panel.hidden = panel !== current;
  picker.querySelector('[data-current-path]').textContent = active.querySelector('b').textContent;
  picker.open = !compact.matches;
  if (focus) {
    current.querySelector('h2').focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }
}

showPath();
compact.addEventListener('change', () => { picker.open = !compact.matches; });
window.addEventListener('hashchange', () => showPath(true));
picker.addEventListener('click', event => {
  const link = event.target.closest('[data-route]');
  if (link && link.hash === location.hash) showPath(true);
});
picker.addEventListener('keydown', event => {
  if (event.key === 'Escape' && compact.matches) {
    picker.open = false;
    picker.querySelector('summary').focus();
  }
});
