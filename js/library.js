const one = selector => document.querySelector(selector);
const cards = [...document.querySelectorAll('article')];
const topics = [...document.querySelectorAll('.filters [data-topic]')];
const search = one('input'), sort = one('select');
const storageKey = 'sf-bookmarks';
const key = card => card.querySelector('a').pathname;
const belongs = (card, topic) => !topic || (JSON.parse(card.dataset.topics) || []).includes(topic);
let saved = new Set(), timer;
function notify(message) {
  one('#toast').textContent = message;
  clearTimeout(timer);
  timer = setTimeout(() => one('#toast').textContent = '', 2400);
}
function readSaved() {
  try { saved = new Set(JSON.parse(localStorage.getItem(storageKey) || '[]')); }
  catch { notify('浏览器无法读取收藏'); }
}
function render() {
  const params = new URLSearchParams(location.search);
  const topic = params.get('topic') || '', tag = params.get('tag');
  const favorites = params.has('saved');
  search.value = params.get('q') || '';
  sort.value = params.get('sort') === 'old' ? 'old' : 'new';
  one('h1').textContent = favorites ? '我的收藏' : topic || '全部文章';
  topics.forEach(b => {
    b.setAttribute('aria-pressed', !favorites && topic === b.dataset.topic);
    b.querySelector('small').textContent = cards.filter(c => belongs(c,b.dataset.topic)).length;
  });
  one('#saved').setAttribute('aria-pressed',favorites);
  one('#saved small').textContent = cards.filter(c => saved.has(key(c))).length;
  one('#active').replaceChildren();
  if (tag) {
    const clear = document.createElement('button');
    clear.dataset.tag = tag;
    clear.textContent = tag + ' ×';
    one('#active').append(clear);
  }
  document.querySelectorAll('[data-tag]').forEach(b => b.setAttribute('aria-pressed', b.dataset.tag === tag));
  let count = 0;
  for (const card of sort.value === 'old' ? [...cards].reverse() : cards) {
    const marked = saved.has(key(card));
    card.querySelector('.bookmark').setAttribute('aria-pressed',marked);
    card.querySelector('span').textContent = marked ? '已收藏' : '收藏';
    const matchesTag = !tag || [...card.querySelectorAll('[data-tag]')].some(b => b.dataset.tag === tag);
    const content = ['.details','.body','.tags'].map(s => card.querySelector(s).textContent).join(' ');
    card.hidden = !belongs(card,topic) || (favorites && !marked) || !matchesTag ||
      !content.toLowerCase().includes(search.value.trim().toLowerCase());
    if (!card.hidden) count++;
    if (one('#papers').dataset.order !== sort.value) one('#papers').append(card);
  }
  one('#papers').dataset.order = sort.value;
  one('#empty').hidden = !!count;
  one('#empty p').textContent = tag || search.value ? '没有匹配的文章' : favorites ? '还没有收藏，点击文章下方的「收藏」即可保存在本机。' : '这个分类还没有文章';
}
function change(values, replace = false) {
  const url = new URL(location.href);
  for (const [k,v] of Object.entries(values)) v ? url.searchParams.set(k,v) : url.searchParams.delete(k);
  history[replace ? 'replaceState' : 'pushState'](null,'',url);
  render();
}
search.oninput = () => change({q:search.value},true);
sort.onchange = () => change({sort:sort.value});
document.addEventListener('click', async event => {
  const b = event.target.closest('button');
  if (!b) return;
  if (b.hasAttribute('data-topic') || b.id === 'saved') {
    change({topic:b.dataset.topic,saved:b.id === 'saved' ? '1' : '',q:'',tag:''});
  } else if (b.hasAttribute('data-tag')) {
    change({tag:b.getAttribute('aria-pressed') === 'true' ? '' : b.dataset.tag});
  } else {
    const card = b.closest('article');
    if (b.matches('.copy')) {
      const url = card.querySelector('a').href;
      try { await navigator.clipboard.writeText(url); notify('链接已复制'); }
      catch { window.prompt('请复制文章链接',url); }
    } else if (b.matches('.bookmark')) {
      const next = new Set(saved), id = key(card);
      next.has(id) ? next.delete(id) : next.add(id);
      try { localStorage.setItem(storageKey,JSON.stringify([...next])); }
      catch { notify('无法保存，请允许浏览器本地存储'); return; }
      saved = next;
      render();
      notify(saved.has(id) ? '已收藏到此浏览器' : '已取消收藏');
    }
    return;
  }
  window.scrollTo(0,0);
});
window.onpopstate = render;
window.onstorage = () => {readSaved(); render();};
readSaved();
render();
