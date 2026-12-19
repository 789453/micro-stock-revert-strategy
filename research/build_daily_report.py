"""Build the self-contained local reading copy from published outputs."""
import base64
from pathlib import Path
import json
import markdown
from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent
ROOT = "https://github.com/789453/micro-stock-revert-strategy/blob/codex/daily-reversal-rolling/"
md = (HERE/"DAILY_REPORT.md").read_text(encoding="utf-8-sig")
doc = BeautifulSoup(markdown.markdown(md,extensions=["tables"]),"html.parser")
for im in doc.select("img"):
    png = (HERE/im["src"]).read_bytes()
    im["src"] = "data:image/png;base64,"+base64.b64encode(png).decode("ascii")
for a in doc.select("a"):
    url = a["href"]
    if not url.startswith("https://"):
        a["href"] = ROOT+(HERE/url).resolve().relative_to(HERE.parent).as_posix()
for t in doc.select("table"):
    t.wrap(doc.new_tag("div",attrs={"class":"scroll"}))
for i,h in enumerate(doc.select("h2")):
    h["id"] = f"sec{i}"
rows = json.loads((HERE/"r68_results.json").read_text(encoding="utf8"))["rows"]
style = """
:root{color-scheme:light;background:#edf3f5;color:#19344b;font-family:"Microsoft YaHei","PingFang SC",sans-serif}
*{box-sizing:border-box}body{margin:auto;max-width:1050px;background:white;padding:36px 6% 80px;line-height:1.9}
h1{font-size:clamp(28px,4vw,43px);margin:0;line-height:1.38}
h2{font-size:23px;margin:50px 0 20px;border-top:1px solid #cedeeb;padding-top:26px;line-height:1.55}
h1+p,.sub{font-size:14px;color:#4b6779}p,li{font-size:16px}li{margin:10px 0}
img{display:block;width:100%;height:auto} a{color:#006f68;text-underline-offset:4px}
header{color:#00766d;font-weight:bold;letter-spacing:2px;font-size:13px;padding-bottom:25px}
table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.65;font-variant-numeric:tabular-nums}
td,th{padding:10px;border-bottom:1px solid #dce7ec}th{background:#153652;color:white;white-space:nowrap}
tr:nth-child(even){background:#f4f8fa} .scroll{overflow:auto;margin:24px 0} .scroll table{min-width:640px}
strong{color:#112f44}select{font:inherit;border:1px solid #99b4c4;border-radius:4px;padding:3px 10px;color:#173650}
#list td{text-align:right;white-space:nowrap}#list td:first-child{text-align:left}
#list th{text-align:right}#list th:first-child{text-align:left}
@media(max-width:650px){body{padding:24px 18px 48px}h2{font-size:20px}p,li{font-size:15px}ul{padding-left:20px}}
@media print{body{padding:0}img,table,tr{break-inside:avoid}h2{break-after:avoid}.scroll{overflow:visible}.scroll table{min-width:0}header,select{display:none}}
"""
script = """
const data=ROWS, sel=document.getElementById('choice');
for (const v of new Set(data.map(r=>r.version))) sel.add(new Option(v,v));
function render(){
 const body=document.querySelector('#list tbody');body.replaceChildren();
 for (const r of data.filter(a=>!sel.value||a.version===sel.value)){
 const row=body.insertRow();
 for(const v of [r.version+' '+r.arm,r.phase,r.n,(r.mean*1e4).toFixed(1),r.gross.toFixed(2),r.adjusted.toFixed(2),r.upper.toFixed(2),(r.worst*100).toFixed(2)+'%']){
 row.insertCell().textContent=v;
 }
 }
}
sel.addEventListener('change',render);render();
""".replace("ROWS",json.dumps(rows))
html = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>微盘反转的收益来自哪里？</title><style>""" + style + """</style>
<body><header>沪深北 A 股　 /　 日频研究　 /　 2026.12</header>""" + str(doc) + """
<h2>附表　查看各实验的三个起点</h2>
<p class="sub">可筛选版本。每行保留该实验的共同报价日。H 为跌幅，B、M、C 的含义按各卡定义，R65 的 D、F 为防御对照。上限为指定重抽下的一侧近似 95% 同时上限。</p>
<label>实验　<select id="choice"><option value="">全部 81 条</option></select></label>
<div class="scroll"><table id="list"><thead><tr><th>选法</th><th>起点</th><th>期数</th><th>毛均值 bp</th><th>毛夏普</th><th>减 30 bp</th><th>上限</th><th>最差单期</th></tr></thead><tbody></tbody></table></div>
<script>""" + script + """</script></body></html>"""
(HERE/"DAILY_REPORT.html").write_text(html,encoding="utf8")
