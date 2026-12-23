// A MathJax heading's textContent loses operators, roots and scripts. Reuse
// its rendered label without creating a second keyboard stop or math menu.
export function headingLabel(target, link, before = '', after = '') {
  const ready = window.MathJax?.startup?.promise;
  if (!link.dataset.title || !ready) {
    target.textContent = before + (link.dataset.title || link.textContent) + after;
    return;
  }

  const label = document.createElement('span');
  target.replaceChildren(before, label, after);
  ready.then(() => {
    if (label.parentNode !== target) return;
    const copy = link.cloneNode(true);
    for (const node of copy.querySelectorAll('[tabindex], [id], [ctxtmenu_counter]')) {
      node.removeAttribute('tabindex');
      node.removeAttribute('id');
      node.removeAttribute('ctxtmenu_counter');
    }
    label.append(...copy.childNodes);
  }, () => { label.textContent = link.dataset.title; });
}
