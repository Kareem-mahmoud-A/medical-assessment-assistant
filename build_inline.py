"""Build a single-file version of the app (all CSS, JS and data inlined) for publishing."""
import json, os, re

S = '/workspace/build/med/site'
OUT = '/workspace/build/med/publish'
os.makedirs(OUT, exist_ok=True)

html = open(S + '/index.html', encoding='utf-8').read()
css = open(S + '/assets/css/style.css', encoding='utf-8').read()
js = ''.join(open(f'{S}/assets/js/{n}.js', encoding='utf-8').read() for n in ['labs', 'imaging', 'engine'])

data = {}
for name in os.listdir(S + '/data'):
    data[name] = json.load(open(f'{S}/data/{name}', encoding='utf-8'))

app = open(S + '/assets/js/app.js', encoding='utf-8').read()
app = app.replace('const load = (p) => fetch("data/" + p).then((r) => r.json());',
                  'const load = (p) => Promise.resolve(window.__DATA__[p]);')
app = app.replace('(async function () {', '(async function () {', 1)

html = html.replace('<link rel="stylesheet" href="assets/css/style.css">', '<style>\n' + css + '\n</style>')
scripts = re.compile(r'<script src="assets/js/(labs|imaging|engine|app)\.js"></script>\n?')
html = scripts.sub('', html)
inline = ('<script>\nwindow.__DATA__ = ' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n'
          + js + '\n' + app + '\n</script>\n</body>')
html = html.replace('</body>', inline)

open(OUT + '/index.html', 'w', encoding='utf-8').write(html)
print('index.html', round(os.path.getsize(OUT + '/index.html') / 1024), 'KB')
for n in ['README.md']:
    open(f'{OUT}/{n}', 'w', encoding='utf-8').write(open(f'{S}/{n}', encoding='utf-8').read())
print('ok')
