"""Build START_HERE.html with Python 3.10+ and Pandoc 3. No build tools needed to read it."""
from html import escape, unescape
from pathlib import Path
import posixpath
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "https://github.com/HaydenMing/IrisTensor/blob/main/"
GUIDES = {"README.zh-CN.md": "zh", "README.md": "en"}


def link(match):
    """Map links relative to docs/ into the extracted source tree or the online docs."""
    href = unescape(match[1])
    if href.startswith(("#", "https://", "http://", "mailto:")):
        return match[0]
    path, _, anchor = href.partition("#")
    name = posixpath.normpath(posixpath.join("docs", path))
    if name.startswith("docs/") and name[5:] in GUIDES:
        lang = GUIDES[name[5:]]
        url = "#" + lang + ("-" + anchor if anchor else "")
    else:
        url = name if name.startswith("examples/") else REMOTE + name
        if anchor:
            url += "#" + anchor
    return 'href="' + escape(url, quote=True) + '"'


def guide(filename, lang):
    page = subprocess.run(
        ["pandoc", "--from=gfm-raw_html", "--to=html5", "--no-highlight", "--wrap=none",
         "--id-prefix=" + lang + "-", str(ROOT / "docs" / filename)],
        check=True, stdout=subprocess.PIPE, encoding="utf-8",
    ).stdout
    page = re.sub(r'href="([^"]+)"', link, page)
    sections = re.findall(r'<h2 id="([^"]+)">(.+?)</h2>', page)
    if not sections or page.count("<h1 ") != 1:
        raise ValueError(f"Expected one title and at least one section in {filename}")
    links = []
    for key, title in sections:
        label = re.sub(r"^\d+[.、)]\s*", "", re.sub(r"<[^>]*>", "", title))
        links.append(f'<a href="#{key}">{label}</a>')
    # The sidebar replaces the inline chapter links used on GitHub.
    page = re.sub(rf'<p><a href="#{lang}-1-[^"]+">1 [^<]+</a>.*?</p>', "", page)
    page = page.replace("<table", '<div class="table"><table').replace("</table>", "</table></div>")
    caption = "操作手册" if lang == "zh" else "User guide"
    return f"""<section id="{lang}" lang="{'zh-CN' if lang == 'zh' else lang}">
    <aside><details open><summary>{caption}</summary><nav>{''.join(links)}</nav></details></aside>
    <article>{page}</article></section>"""


CSS = """
*{box-sizing:border-box}
:root{--ink:#18273b;--accent:#00675e;--line:#d6e2e5;--paper:#f6f9fb;--top:64px;
  scroll-padding-top:calc(var(--top) + 20px)}
body{margin:0;color:var(--ink);background:var(--paper);
  font:16px/1.72 "Segoe UI",system-ui,"Microsoft YaHei",sans-serif}
a{color:var(--accent);text-underline-offset:3px;overflow-wrap:anywhere}
a:hover{color:#0b488d}
header{position:sticky;top:0;z-index:3;background:#fff;border-bottom:1px solid var(--line)}
.bar,section{max-width:1190px;margin:auto;padding:0 30px}
.bar,.brand,.switch,.tools{display:flex;align-items:center;gap:10px}
.bar,.tools{justify-content:space-between}
.bar{height:var(--top)}
.brand{font-size:21px;letter-spacing:-.6px;font-weight:700;color:var(--ink);text-decoration:none}
.brand small{font:600 12px/1.6 Consolas,monospace;color:var(--accent);letter-spacing:0}
.switch{font-size:13px;font-weight:600;gap:2px;border:1px solid var(--line);padding:3px;border-radius:9px}
.switch a{padding:4px 11px;line-height:1.6;text-decoration:none;border-radius:6px}
.switch [aria-current]{color:white;background:var(--accent)}
section:not([hidden]){display:grid;grid-template-columns:235px minmax(0,1fr);gap:40px;
  align-items:start;padding-top:32px;padding-bottom:80px}
aside{position:sticky;top:calc(var(--top) + 30px);max-height:calc(100vh - var(--top) - 48px);overflow:auto}
summary{cursor:pointer;font-size:13px;letter-spacing:1.3px;text-transform:uppercase;
  color:#506478;font-weight:700;padding:10px 12px}
nav{counter-reset:item;margin-top:8px}
nav a{display:flex;align-items:baseline;gap:12px;counter-increment:item;font-size:14px;line-height:1.5;
  color:#33495e;text-decoration:none;padding:10px 12px;margin:2px 0;border-radius:7px}
nav a:before{content:counter(item,decimal-leading-zero);font:600 12px Consolas,monospace;color:#5b717f}
nav a:hover,nav [aria-current]{background:#dff1ec;color:var(--accent);font-weight:600}
article{background:white;padding:clamp(20px,4vw,52px);border:1px solid var(--line);border-radius:16px;
  overflow-wrap:anywhere;min-width:0}
h1,h2,h3{line-height:1.32;margin:1.4em 0 .65em;text-wrap:balance}
h1{font-size:clamp(27px,3.2vw,38px);margin:0;letter-spacing:-.6px}
h1+p{font-size:14px;color:#526879}
h2{font-size:24px;margin-top:2em;padding-top:1.4em;border-top:1px solid var(--line)}
h3{font-size:19px;color:#154772}
p,ul,ol{margin:.8em 0}
ul,ol{padding-left:1.45em}
li+li{margin-top:.45em}
blockquote{margin:1.2em 0;background:#eff9f6;padding:2px 18px;border-left:3px solid #008b7b}
code{font: .9em/1.55 Consolas,"Cascadia Mono",monospace;background:#edf3f7;color:#163e68;
  padding:.1em .28em;border-radius:4px}
pre,.tools{background:#142537;color:#edf7ff;border-radius:9px}
pre{overflow:auto;padding:16px 20px;line-height:1.5;margin:1.2em 0}
pre code{padding:0;background:none;color:inherit;font-size:14px}
.tools{background:#22384f;border-radius:9px 9px 0 0;margin-top:1.2em;padding:7px 12px 7px 20px;
  font:600 12px/1.6 "Segoe UI",sans-serif;color:#b8efdf}
.tools+pre{margin-top:0;border-radius:0 0 9px 9px}
button{font:inherit;color:#eef7ff;background:transparent;border:1px solid #69829a;
  cursor:pointer;border-radius:5px;padding:3px 10px}
button:hover{background:#36526e}
.table{overflow:auto;margin:1.2em 0;border:1px solid var(--line);border-radius:9px}
table{border-spacing:0;width:100%;font-size:14.5px;line-height:1.65}
th,td{padding:10px 14px;vertical-align:top;text-align:left;overflow-wrap:normal}
td{border-top:1px solid var(--line)}
th{background:#edf4f6}
td code,th code{overflow-wrap:anywhere}
tr.even{background:#fafcfd}
@media(max-width:890px){
  section:not([hidden]){display:block;padding:14px 16px 32px}
  aside{position:static;max-height:none;margin-bottom:14px}
  details{background:white;border:1px solid var(--line);border-radius:9px;padding:3px 6px}
  .bar{padding:0 16px}
}
@media(max-width:540px){
  :root{--top:56px}
  body{font-size:15px}
  .brand{font-size:18px;gap:6px}
  .brand small{display:none}
  .switch a{padding:4px 7px}
  article{padding:19px 15px;border-radius:10px}
  h2{font-size:21px}
  th,td{padding:8px;min-width:110px}
  pre{padding:12px}
}
@media print{
  :root{--top:0}
  body{font-size:10.5pt;background:white}
  header,aside,.tools{display:none}
  section:not([hidden]){display:block;padding:0}
  article{border:0;padding:0}
  .table,pre{overflow:visible}
  table{font-size:9.5pt}
  pre,pre code{white-space:pre-wrap;color:black;background:white;overflow-wrap:anywhere}
  h1,h2,h3{break-after:avoid}
  pre,tr{break-inside:avoid}
}
"""

JS = """
const compact = matchMedia('(max-width:890px)');
const pages = document.querySelectorAll('main > section');
let entries = [];
function highlight() {
  const active = entries.filter(([,h]) => h.getBoundingClientRect().top < 130).pop() || entries[0];
  for (const [a] of entries) {
    if (a === active[0]) a.setAttribute('aria-current', 'location');
    else a.removeAttribute('aria-current');
  }
}
function showPage() {
  let key = location.hash.slice(1);
  try { key = decodeURIComponent(key); } catch {}
  const target = document.getElementById(key);
  const page = target?.closest('section') || document.getElementById(navigator.language.startsWith('zh') ? 'zh' : 'en');
  for (const item of pages) item.hidden = item !== page;
  document.documentElement.lang = page.lang;
  document.title = page.querySelector('h1').textContent;
  document.querySelector('.brand').href = '#' + page.id;
  for (const a of document.querySelectorAll('.switch a')) {
    if (a.hash === '#' + page.id) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  }
  page.querySelector('details').open = !compact.matches;
  entries = Array.from(page.querySelectorAll('nav a'), a => [a, document.getElementById(decodeURIComponent(a.hash.slice(1)))]);
  if (target) target.scrollIntoView();
  highlight();
}
async function copyCode(button, code, zh) {
  try {
    await navigator.clipboard.writeText(code.textContent);
    button.textContent = zh ? '已复制' : 'Copied';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(code);
    const selection = getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    button.textContent = zh ? '已选中，请按 Ctrl+C' : 'Selected · press Ctrl+C';
  }
  setTimeout(() => button.textContent = zh ? '复制' : 'Copy', 3000);
}
for (const code of document.querySelectorAll('pre > code')) {
  const pre = code.parentElement, zh = pre.closest('section').id === 'zh';
  const bar = document.createElement('div'), button = document.createElement('button');
  bar.className = 'tools';
  bar.textContent = ({powershell:'PowerShell', python:'Python', csv:'CSV', text:zh?'文本':'Text'})[pre.className] || pre.className;
  button.textContent = zh ? '复制' : 'Copy';
  button.setAttribute('aria-live','polite');
  button.onclick = () => copyCode(button, code, zh);
  bar.append(button);
  pre.before(bar);
}
showPage();
addEventListener('hashchange', showPage);
addEventListener('scroll', highlight, {passive:true});
compact.addEventListener('change', () => {
  for (const d of document.querySelectorAll('details')) d.open = !compact.matches;
});
"""


def main():
    pages = "\n".join(guide(name, lang) for name, lang in GUIDES.items())
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version = "([0-9.]+)"', project, re.M)[1]
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>IrisTensor · 操作手册 / User guide</title>
<style>{CSS}</style></head><body>
<header><div class="bar">
<a class="brand" href="#zh"><svg width="27" height="29" viewBox="0 0 28 30" aria-hidden="true">
<path fill="#164a71" d="M1 22 14 15 27 22 14 29Z"/><path fill="#008779" d="M1 15 14 8 27 15 14 22Z"/>
<path fill="#50d5b2" d="M1 8 14 1 27 8 14 15Z"/></svg>IrisTensor <small>v{version}</small></a>
<div class="switch"><a href="#zh" lang="zh-CN">简体中文</a><a href="#en" lang="en">English</a></div>
</div></header>
<main>{pages}</main>
<script>{JS}</script></body></html>
"""
    path = ROOT / "START_HERE.html"
    path.write_text(html, encoding="utf-8", newline="\n")
    print(f"{path.name} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
