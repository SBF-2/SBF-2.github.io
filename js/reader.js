const toc = document.querySelector('main > details');
if (toc) {
  const headings = document.querySelectorAll('article :is(h1,h2,h3,h4)[id]');
  const base = Math.min(...Array.from(headings, h => Number(h.tagName[1])));
  for (const heading of headings) {
    const link = document.createElement('a');
    link.textContent = heading.textContent;
    link.href = '#' + encodeURIComponent(heading.id);
    link.style.paddingLeft = (Number(heading.tagName[1]) - base) * 10 + 'px';
    toc.append(link);
  }
  toc.hidden = !headings.length;
  const desktop = matchMedia('(min-width:1230px)');
  toc.open = desktop.matches;
  desktop.addEventListener('change', e => { toc.open = e.matches; });
}
