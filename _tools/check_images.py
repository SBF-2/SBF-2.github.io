"""Check local post images against exact paths in the generated site."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit, unquote
import sys
import unicodedata

root = Path(sys.argv[1])
normalize = lambda s: unicodedata.normalize('NFC', s)
files = {normalize(p.relative_to(root).as_posix()) for p in root.rglob('*') if p.is_file()}
missing = []

class Images(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag != 'img':
            return
        src = dict(attrs).get('src', '')
        url = urlsplit(urljoin('/' + page, src))
        if url.netloc or url.scheme:
            print('外部图片需另行检查', src)
        elif not src or normalize(unquote(url.path).lstrip('/')) not in files:
            missing.append((page, src))

pages = list(root.glob('[0-9][0-9][0-9][0-9]/*/*/*/index.html'))
if not pages:
    sys.exit('未找到文章，请先构建并传入正确的输出目录')
for path in pages:
    page = path.relative_to(root).as_posix()
    Images().feed(path.read_text(encoding='utf-8'))
for page, src in missing:
    print('缺少图片', page, src)
print(f'检查了 {len(pages)} 篇文章，发现 {len(missing)} 张本地图片缺失')
sys.exit(bool(missing))
