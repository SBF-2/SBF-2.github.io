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

const article = document.querySelector('article');
const typeface = document.querySelector('#typeface');
function setFont(sans) {
  article.classList.toggle('sans', sans);
  typeface.textContent = sans ? '黑体' : '宋体';
  typeface.title = sans ? '切换到宋体' : '切换到黑体';
}
try { setFont(localStorage.getItem('sf-font') === 'sans'); } catch { setFont(false); }
typeface.hidden = false;
typeface.onclick = () => {
  setFont(!article.classList.contains('sans'));
  try { localStorage.setItem('sf-font', article.classList.contains('sans') ? 'sans' : 'serif'); } catch {}
};

// Kramdown converts double dollars to TeX delimiters before the page reaches the browser.
if (window.renderMathInElement) {
  renderMathInElement(article, {
    delimiters: [
      {left: '$$', right: '$$', display: true},
      {left: '\\[', right: '\\]', display: true},
      {left: '\\(', right: '\\)', display: false},
      {left: '$', right: '$', display: false}
    ],
    ignoredClasses: ['no-math', 'katex'],
    throwOnError: false
  });
}
