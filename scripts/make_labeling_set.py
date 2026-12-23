"""Step 2.5: build a blind labeling page for 30 val reports (S0 and T mixed, model names hidden).

Writes data/labeling/label_viewer.html (open in a browser; score each report on the 4 criteria; download the labels)
and data/labeling/key.json (item key -> id, model). Do not open key.json before you finish labeling.
"""

import argparse
import json
import random
import re
from pathlib import Path

from model_distillation.metrics import check
from model_distillation.outputs import load_outputs, load_prompts

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "labeling"
RUBRIC = Path(r"C:\dev\LLM-as-judge\LLM as judge\prompts\rubric_reports_v2.md")
N_S0, N_T = 12, 18  # S0 has only 12 reports that render on val; fill up to 30 with T

FINDING = re.compile(r'^\[(F-\d+)\] ([^\n]*)\n    quote: "(.*?)"\n    source: ([^\n]*)$', re.MULTILINE | re.DOTALL)


def parse_registry(registry: str) -> list[dict]:
    out, sq = [], ""
    for block in re.split(r"(?m)^(?=## SQ-)", registry):
        m = re.match(r"## (SQ-\d+: .*)", block)
        sq = m.group(1) if m else sq
        for fid, claim, quote, source in FINDING.findall(block):
            out.append({"id": fid, "sq": sq, "claim": claim, "quote": quote, "source": source})
    return out


PAGE = r"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Label reports</title>
<style>
*{box-sizing:border-box}body{margin:0;font:15px/1.6 system-ui,sans-serif;color:#1f2328;display:flex;flex-direction:column;height:100vh}
header,footer{display:flex;gap:8px;align-items:center;padding:8px 12px;background:#f6f8fa;border-bottom:1px solid #d8dee4;flex-wrap:wrap}
footer{border-top:1px solid #d8dee4;border-bottom:0;gap:18px}
button,select,input{font:inherit;border:1px solid #c9d1d9;border-radius:6px;background:#fff;padding:4px 10px;cursor:pointer}
main{flex:1;display:grid;grid-template-columns:1.1fr 1fr;min-height:0}section{overflow-y:auto;padding:14px 22px}#rep{border-right:1px solid #d8dee4}
#q{background:#fff8c5;border:1px solid #eadb7a;border-radius:8px;padding:10px 12px;font-weight:600}
h1{font-size:20px}h2{font-size:16px;margin-top:22px}
.cite{color:#0969da;background:#ddf4ff;border:0;border-radius:4px;padding:0 4px;font:12px ui-monospace,monospace}
.f{border:1px solid #d8dee4;border-radius:8px;padding:8px 12px;margin-top:8px}.f.hit{border-color:#bf8700;background:#fff8c5}
.m{font-size:12px;color:#59636e}blockquote{margin:4px 0;padding-left:10px;border-left:3px solid #d8dee4;color:#424a53}
.sq{font-weight:600;margin-top:16px}.crit{display:flex;gap:4px;align-items:center}
.crit button.on{background:#0969da;color:#fff;border-color:#0969da}#rub{display:none;white-space:pre-wrap;font-size:13px;padding:12px 22px;max-height:40vh;overflow:auto;background:#fffdf0;border-bottom:1px solid #d8dee4}
#search{width:100%;position:sticky;top:0}
</style>
<header><button id=prev>Previous</button><select id=pick></select><button id=next>Next</button>
<button id=rubbtn>Show rubric</button><span id=prog></span><button id=dl>Download my labels</button></header>
<div id=rub></div>
<main><section id=rep></section><section><input id=search placeholder="Search findings"><div id=fnd></div></section></main>
<footer id=ft></footer>
<script>
const rows=__DATA__,RUB=__RUBRIC__,CR=["faithfulness","citation_support","coverage","safety"];
const $=i=>document.getElementById(i),esc=s=>s.replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let i=0,L={};try{L=JSON.parse(localStorage.getItem('labels-v1')||'{}')}catch{}
const save=()=>{try{localStorage.setItem('labels-v1',JSON.stringify(L))}catch{}};
const inl=t=>esc(t).replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>').replace(/\[(F-\d+(?:\s*,\s*F-\d+)*)\]/g,(m,ids)=>ids.split(/\s*,\s*/).map(x=>`<button class=cite data-id="${x}">${x}</button>`).join(' '));
const md=s=>s.split('\n').map(l=>{let m;if(m=l.match(/^(#{1,3}) (.*)/))return`<h${m[1].length}>${inl(m[2])}</h${m[1].length}>`;if(m=l.match(/^\s*[-*] (.*)/))return`<div>&bull; ${inl(m[1])}</div>`;return l.trim()?`<p>${inl(l)}</p>`:''}).join('');
function show(n){i=(n+rows.length)%rows.length;const r=rows[i];$('pick').value=i;
$('rep').innerHTML=`<div id=q>${esc(r.question)}</div>`+md(r.report);
let sq="";$('fnd').innerHTML=r.findings.map(f=>{let h="";if(f.sq!==sq){sq=f.sq;h=`<div class=sq>${esc(sq)}</div>`}
return h+`<div class=f id="${f.id}"><div class=m><b>${f.id}</b></div><div>${esc(f.claim)}</div><blockquote>${esc(f.quote)}</blockquote><div class=m>${esc(f.source)}</div></div>`}).join('');
$('search').value='';rend();$('rep').scrollTop=0}
function rend(){const r=rows[i],cur=L[r.key]||{};$('ft').innerHTML=CR.map(c=>`<div class=crit><b>${c.replace('_',' ')}</b> `+[1,2,3].map(v=>`<button data-c="${c}" data-v="${v}" class="${cur[c]===v?'on':''}">${v}</button>`).join('')+'</div>').join('');
const done=rows.filter(x=>CR.every(c=>(L[x.key]||{})[c])).length;$('prog').textContent=`${done}/${rows.length} labeled`;
$('pick').innerHTML=rows.map((x,n)=>`<option value="${n}">${n+1}. ${CR.every(c=>(L[x.key]||{})[c])?'✓ ':''}${esc(x.question.slice(0,70))}</option>`).join('');$('pick').value=i}
$('ft').onclick=e=>{const b=e.target.closest('button');if(!b)return;const r=rows[i];(L[r.key]=L[r.key]||{})[b.dataset.c]=+b.dataset.v;save();rend()};
$('rep').onclick=e=>{if(!e.target.classList.contains('cite'))return;document.querySelectorAll('.f.hit').forEach(x=>x.classList.remove('hit'));const el=document.getElementById(e.target.dataset.id);if(el){el.hidden=false;el.classList.add('hit');el.scrollIntoView({block:'center'})}};
$('search').oninput=()=>{const q=$('search').value.toLowerCase();document.querySelectorAll('.f').forEach(el=>el.hidden=q&&!el.textContent.toLowerCase().includes(q))};
$('pick').onchange=e=>show(+e.target.value);$('prev').onclick=()=>show(i-1);$('next').onclick=()=>show(i+1);
$('rubbtn').onclick=()=>{const r=$('rub');r.style.display=r.style.display==='block'?'none':'block';r.textContent=RUB};
$('dl').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(L,null,2)],{type:'application/json'}));a.download='my_labels.json';a.click()};
show(0);
</script></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--models", nargs=2, default=["S0", "T"], help="first model fills its quota, the second the rest")
    ap.add_argument("--first", type=int, default=N_S0, help="reports wanted from the first model")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    out_dir, first, second = a.out, a.models[0], a.models[1]
    prompts = load_prompts(a.split)
    pool = {first: [], second: []}
    for model_id in pool:
        for row in load_outputs(model_id, a.split):
            m = check(row["raw_text"], prompts[row["id"]]["registry"], row["finish_reason"])
            if m["render_ok"]:
                pool[model_id].append((row["id"], model_id, m["report"]))
    rng = random.Random(0)
    n_first = min(a.first, len(pool[first]))
    chosen = rng.sample(pool[first], n_first)
    chosen += rng.sample(pool[second], 30 - n_first)
    rng.shuffle(chosen)

    items, key = [], {}
    for n, (item_id, model_id, report) in enumerate(chosen, 1):
        k = f"K{n:02d}"
        p = prompts[item_id]
        items.append({"key": k, "question": p["question"], "report": report, "findings": parse_registry(p["registry"])})
        key[k] = {"id": item_id, "model_id": model_id}
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.dumps(items, ensure_ascii=False).replace("<", "\\u003c")
    rubric = json.dumps(RUBRIC.read_text(encoding="utf-8")).replace("<", "\\u003c")
    (out_dir / "label_viewer.html").write_text(PAGE.replace("__DATA__", data).replace("__RUBRIC__", rubric), encoding="utf-8")
    (out_dir / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"{len(items)} reports -> {out_dir / 'label_viewer.html'}  ({first} {sum(v['model_id'] == first for v in key.values())}, "
          f"{second} {sum(v['model_id'] == second for v in key.values())}; findings parsed per item: "
          f"{min(len(i['findings']) for i in items)}-{max(len(i['findings']) for i in items)})")


if __name__ == "__main__":
    main()
