"""Create one offline HTML document with self-contained, keyboard-accessible panels."""
from pathlib import Path
import json
import base64
from html import escape
from bs4 import BeautifulSoup
import markdown

HERE = Path(__file__).resolve().parent
ROOT = "https://github.com/789453/micro-stock-revert-strategy/blob/codex/daily-reversal-rolling/"


def read(i):
    return json.loads((HERE/f"r{i}_results.json").read_text(encoding="utf8"))


def table(headers,rows):
    head = "".join(f'<th scope="col">{escape(str(c))}</th>' for c in headers)
    body = "".join("<tr>"+"".join(f"<td>{escape(str(c))}</td>" for c in row)+"</tr>" for row in rows)
    return f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def chooser(key,title,options,caption):
    tabs,views = [],[]
    for i,(name,view) in enumerate(options):
        uid = f"{key}-{i}"
        check = " checked" if i==0 else ""
        tabs.append(f'<input type="radio" name="{key}" id="{uid}" aria-controls="{uid}-detail"{check}>'
                    f'<label for="{uid}">{name}</label>')
        views.append(f'<div id="{uid}-detail" class="view v{i}"><b class="print">{name}</b>{view}</div>')
    return (f'<fieldset><legend>{title}</legend>'+''.join(tabs)+''.join(views)
            +f'<div class="note">{caption}</div></fieldset>')


def arm_view(s):
    rows = []
    for field,label in [("H","前十"),("J","同档替代"),("H2","第 11–20 名"),("HJ","前十减同档替代"),("HH2","前十减次十")]:
        rows.append([label]+[f"{s[field+'_'+k]*1e4:+.2f}" for k in ["y3","peer","a3"]]
                    +[f"{s[field+'_tail']*100:+.2f}" if field in ["HJ","HH2"] else f"{s[field+'_tail']*100:.2f}"])
    return (f'<div class="metrics"><span><strong>{s["days"]:,}</strong> 共同日</span>'
            f'<span><strong>{s["common_names"]:.2f}</strong> 同档替代与次十的平均重合只数</span></div>'
            +table(["同日组合","原价 bp","参照 bp","相对 bp","触尾 % 或差值 pp"],rows))


def sections():
    r70,r73,r77,r78 = map(read,[70,73,77,78])
    group = table(["弱段起点","终点","弱日","原差 bp","共同涨跌 bp","历史截距 bp","剩余 bp"],
                  [[r["first"],r["last"],r["days"]]+[f'{r["diff_"+k]*1e4:+.2f}' for k in
                    ["y","common_part","intercept","residual"]] for r in r70["episodes"]])
    folds = table(["折次","训练起日","预测末日","训练日","共同日","历史权重","外层系数","过往 B 的 IC"],
                  [[r["start"][:4]+(" 上" if r["start"].endswith("01") else " 下"),r["train"],r["last"],
                    r["train_days"][2],r["days"],f'{r["shrink"]:.4f}',f'{r["outer"]["coef"]:+.4f}',
                    f'{r["previous_ic"]["B"]:.4f}' if r["previous_ic"]["B"] is not None else "未形成"]
                   for r in r73["folds"]])
    arm = [("全部",r77["full"]),("弱市",r77["state"]["weak"]),("震荡",r77["state"]["mid"]),
           ("强市",r77["state"]["strong"]),("末两年",r77["late"])]
    by_year = table(["年份","共同日","H 原价","J 原价","H 减 J","H 相对","J 相对"],
                    [[k,t["days"]]+[f"{t[j]*10000:+.2f}" for j in ["H_y3","J_y3","HJ_y3","H_a3","J_a3"]]
                     for k,t in r77["year"].items()])
    cost = []
    for c,tag in [(.003,"往返 30 bp"),(0.,"零摩擦")]:
        rows = [[r["phase"],r["n"],f'{r["H"]:.3f}',f'{r["J"]:.3f}',f'{r["higher"]:.3f}',
                 f'{r["upper"]:.3f}',f'{r["both_loss"]*100:.2f}%',f'{r["both_tail"]*100:.2f}%']
                for r in r78.values() if r["cost"]==c]
        cost.append((tag,table(["起点","期数","H","J","事后取高","连续上界","两组均亏","均亏至少 5%"],rows)))
    return {
        1:'<details><summary>展开七段弱市的完整分解</summary>'+group+'</details>',
        4:'<details><summary>展开 16 个半年训练窗口与历史权重</summary>'+folds+
          '<div class="note">每折开始前用此前 20 个月已到期的预测计算历史 IC，少于 60 日不列。外层系数只用于事后解释。</div></details>',
        8:chooser("state","切换市场状态，比较同样名额下的收益",[(name,arm_view(t)) for name,t in arm],
                  "原价等于参照加相对，末位有舍入差。触尾为前三日任一收盘相对买价跌至少 5%，两组之差用百分点。")+
          '<details><summary>逐年查看同档替代结果 · 单位 bp</summary>'+by_year+'</details>',
        9:chooser("cost","切换成本假设，查看各起点的条件夏普",cost,
                  "H 与 J 来自事前排名。事后取高和连续上界使用未来报价，仅用于判断可行空间。")
    }


STYLE = """
:root{--ink:#13344d;--green:#006c61;--gray:#536c7b;--line:#d6e2e6;--paper:#fff;
font-family:'Microsoft YaHei','PingFang SC','Noto Sans CJK SC',sans-serif;color:var(--ink);
background:#f1f5f6;font-size:16px;line-height:1.87;scroll-behavior:smooth}
*{box-sizing:border-box}body{margin:0 auto;max-width:1120px;background:white}
header,article,footer{padding-left:7%;padding-right:7%}
header{padding-top:30px;color:var(--green);letter-spacing:2px;font-weight:bold;font-size:13px}
header span{float:right;font-variant-numeric:tabular-nums}
nav{display:flex;flex-wrap:wrap;gap:8px 18px;border-bottom:1px solid var(--line);padding:12px 7% 18px}
nav a{font-weight:bold;font-size:14px;text-decoration:none}
a{color:var(--green);text-underline-offset:4px}a:hover{text-decoration:underline}
h1{font-size:clamp(28px,4vw,42px);margin:30px 0 8px;line-height:1.45}
h1+p,.note,footer{color:var(--gray);font-size:14px}
h1+p+p{font-size:18px;line-height:1.85;border-left:4px solid var(--green);padding:2px 0 2px 20px;margin-top:24px}
h2{font-size:clamp(21px,2.6vw,27px);margin:48px 0 16px;padding-top:22px;border-top:1px solid var(--line);
line-height:1.5;scroll-margin-top:12px}h3{font-size:19px;margin:32px 0 12px}
p{margin:13px 0}li{margin:8px 0}ul,ol{padding-left:24px}strong{color:#0a4e51}
img{display:block;width:100%;height:auto;margin:14px auto}
.scroll{overflow:auto;margin:18px 0}table{min-width:560px;width:100%;border-collapse:collapse;font-size:14px;
font-variant-numeric:tabular-nums;line-height:1.6}th,td{padding:10px 11px;white-space:nowrap;text-align:right;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}th{background:var(--ink);color:white}tr:nth-child(even){background:#eff5f6}
details{margin-top:16px;padding:12px 18px;border:1px solid var(--line);border-radius:7px}
summary{cursor:pointer;font-weight:bold;color:var(--green)}
fieldset{min-width:0;margin:28px 0 14px;padding:15px 20px 19px;border:1px solid #b7d4cf;border-radius:8px;background:#f7fbfa}
legend{font-weight:bold;font-size:18px;padding:0 8px}input{position:absolute;opacity:0;pointer-events:none}
label{display:inline-block;font-weight:bold;color:var(--green);padding:5px 14px;border:1px solid #bed6d1;
background:white;border-radius:5px;font-size:14px;margin:3px 7px 3px 0;cursor:pointer}
input:checked+label{background:var(--green);border-color:var(--green);color:white}
input:focus-visible+label{outline:3px solid #fb9e56;outline-offset:2px}
.metrics{display:flex;flex-wrap:wrap;gap:8px 24px;padding-top:14px;font-size:14px}
.metrics strong{font-size:22px;padding-right:5px}.view,.print{display:none}
footer{margin-top:32px;padding-bottom:36px}footer a{float:right}
@media(max-width:660px){header,article,footer,nav{padding-left:5%;padding-right:5%}header{letter-spacing:0}
fieldset{padding:10px}h1+p+p{font-size:16px}label{padding:4px 9px}}
@media print{body{max-width:none}header,article,footer{padding-left:0;padding-right:0}
nav,label,input{display:none}.view,.print{display:block}h2,h3{break-after:avoid}
img,table,.view{break-inside:avoid}th,td{padding:5px}th{background:white;color:black}a{color:inherit}table{font-size:11px}}
""" + "\n".join(f'input[id$="-{i}"]:checked ~ .v{i}{{display:block}}' for i in range(5))


def build():
    raw = (HERE/"MECHANISM_REPORT.md").read_text(encoding="utf8")
    doc = BeautifulSoup(markdown.markdown(raw,extensions=["tables"]),"html.parser")
    for im in doc.select("img"):
        im["src"] = "data:image/png;base64,"+base64.b64encode((HERE/im["src"]).read_bytes()).decode()
    for link in doc.select("a"):
        if not link["href"].startswith("https://"):
            link["href"] = ROOT+(HERE/link["href"]).resolve().relative_to(HERE.parent).as_posix()
    headings = doc.select("h2")
    for i,h in enumerate(headings,1):
        h["id"] = "s"+str(i)
    for i,extra in sections().items():
        headings[i].insert_before(BeautifulSoup(extra,"html.parser"))
    for tab in doc.select("table"):
        tab.wrap(doc.new_tag("div",attrs={"class":"scroll"}))
    labels = "弱市 融资 交易时钟 个股记忆 基本面 规模差 排序 同档替代 夏普上界 下一步".split()
    nav = "".join(f'<a href="#s{i}">{i:02d} {s}</a>' for i,s in enumerate(labels,1))
    content = f"""<!doctype html><html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>小盘股下跌后，谁愿意接盘？ · 日频反转研究</title><style>{STYLE}</style></head>
<body id="top"><header>沪深北 A 股　 /　 日频研究 <span>R70 – R78</span></header>
<nav aria-label="目录">{nav}</nav><article>{doc}</article>
<footer>离线研究报告 · 2026 年 12 月 19 日<a href="#top">回到顶部 ↑</a></footer></body></html>"""
    (HERE/"MECHANISM_REPORT.html").write_text(content,encoding="utf8",newline="\n")


if __name__=="__main__":
    build()
