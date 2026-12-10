"""Live Debate Show - local viewer for consult.py.

Run from the project folder (next to baseline.py and consult.py):

    python show.py            # live mode (calls Groq with your GROQ_API_KEY) + replay of saved JSON
    python show.py --demo     # "live" mode that replays last_consult.json with delays (no API calls)

Then open http://127.0.0.1:8765 (it opens by itself).
"""
import json, os, queue, sys, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 8765
DEMO = "--demo" in sys.argv
RUN_LOCK = threading.Lock()

if not DEMO:
    from dotenv import load_dotenv
    load_dotenv()
    if not os.environ.get("GROQ_API_KEY"):
        from getpass import getpass
        os.environ["GROQ_API_KEY"] = getpass("GROQ_API_KEY: ")
    import baseline as B
    import consult as C
    CACHE = B.load_cache()


def demo_consult(case, on_event):
    path = os.path.join(HERE, "last_consult.json")
    with open(path, encoding="utf-8") as f:
        res = json.load(f)
    for st in res["steps"]:
        time.sleep(2.5)
        on_event(st)
    return res


def list_saved():
    return sorted(f for f in os.listdir(HERE) if f.endswith(".json") and f.startswith("last_consult"))


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        b = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/":
            self._send(200, PAGE.replace("__DEMO__", "true" if DEMO else "false"), "text/html; charset=utf-8")
        elif self.path == "/saved":
            self._send(200, json.dumps(list_saved()), "application/json")
        elif self.path.startswith("/file/"):
            name = os.path.basename(self.path[6:])
            p = os.path.join(HERE, name)
            if name in list_saved() and os.path.exists(p):
                with open(p, "rb") as f:
                    self._send(200, f.read(), "application/json")
            else:
                self._send(404, "not found", "text/plain")
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path != "/run":
            return self._send(404, "not found", "text/plain")
        n = int(self.headers.get("Content-Length", 0))
        case = json.loads(self.rfile.read(n) or b"{}").get("case", "").strip()
        if not case:
            return self._send(400, "empty case", "text/plain")
        if not RUN_LOCK.acquire(blocking=False):
            return self._send(409, "a debate is already running", "text/plain")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        q = queue.Queue()

        def work():
            try:
                if DEMO:
                    res = demo_consult(case, lambda s: q.put(("step", s)))
                else:
                    res = C.consult(case, CACHE, on_event=lambda s: q.put(("step", s)))
                    out = os.path.join(HERE, "last_consult_live.json")
                    with open(out, "w", encoding="utf-8") as f:
                        json.dump(res, f, ensure_ascii=False, indent=1)
                q.put(("done", {"case": case}))
            except Exception as e:  # shown in the page
                q.put(("error", {"message": f"{type(e).__name__}: {e}"}))
            finally:
                RUN_LOCK.release()

        threading.Thread(target=work, daemon=True).start()
        try:
            while True:
                try:
                    kind, payload = q.get(timeout=15)
                except queue.Empty:
                    self.wfile.write(b": ping\n\n"); self.wfile.flush(); continue
                self.wfile.write(f"event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
                if kind in ("done", "error"):
                    break
        except (BrokenPipeError, ConnectionResetError):
            pass


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Live Debate Show</title>
<style>
:root{--bg:#f6f5f1;--card:#fff;--ink:#1d1d1b;--mute:#6b6a64;--line:#e2e0d8;--accent:#2f5d8a;--flip:#c2410c;--ok:#2f7d4f;
--c0:#2f5d8a;--c1:#8a4f9e;--c2:#2f7d4f;--c3:#b7791f;--c4:#a33a3a;--c5:#4b5563}
@media(prefers-color-scheme:dark){:root{--bg:#161614;--card:#1f1f1c;--ink:#ecebe5;--mute:#9a988f;--line:#34332e;--accent:#7fb0e0;--flip:#fb923c;--ok:#6cc08b;
--c0:#7fb0e0;--c1:#c79be0;--c2:#6cc08b;--c3:#e6b45a;--c4:#e58585;--c5:#9ca3af}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,Segoe UI,Roboto,sans-serif}
.wrap{max-width:1100px;margin:0 auto;padding:20px 16px 80px}
h1{font-size:22px;margin:0 0 4px}.sub{color:var(--mute);margin-bottom:16px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;margin-bottom:14px}
textarea{width:100%;min-height:110px;border:1px solid var(--line);border-radius:8px;padding:10px;background:var(--bg);color:var(--ink);font:inherit;resize:vertical}
button,select{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:8px;padding:7px 12px;cursor:pointer}
button.primary{background:var(--accent);color:#fff;border-color:var(--accent)}button:disabled{opacity:.5;cursor:default}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:10px}.grow{flex:1}
.tracker{width:100%;border-collapse:collapse}.tracker th,.tracker td{padding:6px 8px;text-align:left;border-bottom:1px solid var(--line);font-size:13.5px}
.tracker th{color:var(--mute);font-weight:600}.chip{display:inline-block;padding:2px 9px;border-radius:99px;border:1px solid currentColor;font-size:12.5px;white-space:nowrap}
.flip{outline:2px solid var(--flip);outline-offset:1px}.flipmark{color:var(--flip);font-weight:700;margin-left:4px}
.stage{margin:22px 0 8px;font-weight:700;font-size:17px;border-bottom:2px solid var(--line);padding-bottom:4px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}
.dr{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px;animation:in .35s ease}
@keyframes in{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
.dr h3{margin:0 0 2px;font-size:15px}.model{color:var(--mute);font-size:12px;margin-bottom:8px}
.lbl{font-weight:600;font-size:12px;color:var(--mute);text-transform:uppercase;letter-spacing:.04em;margin:9px 0 2px}
.hyp{border-left:3px solid var(--line);padding:2px 0 2px 8px;margin:6px 0}.hyp b{display:block}
.for{color:var(--ok)}.ag{color:var(--flip)}.small{font-size:13.5px}
.wait{color:var(--mute);font-style:italic;padding:10px}
.dots::after{content:"";animation:d 1.2s steps(4) infinite}@keyframes d{0%{content:""}25%{content:"."}50%{content:".."}75%{content:"..."}}
ul{margin:4px 0 4px 18px;padding:0}.err{color:#b91c1c;font-weight:600}
.case{white-space:pre-wrap;font-size:14px}
</style></head><body><div class="wrap">
<h1>Live Debate Show</h1><div class="sub">Three physicians, three blind rounds, one neutral note-taker.</div>

<div class="panel">
  <textarea id="case" placeholder="Paste a clinical case with the question at the end..."></textarea>
  <div class="row">
    <button class="primary" id="go">Start live debate</button>
    <span class="sub" id="demoNote" style="margin:0"></span>
    <span class="grow"></span>
    <select id="saved"><option value="">Replay a saved debate...</option></select>
    <label class="small"><button onclick="document.getElementById('f').click()">Load JSON file</button></label>
    <input type="file" id="f" accept=".json" hidden>
  </div>
  <div class="row" id="ctrl" hidden>
    <button id="prev">&larr; Back</button><button id="next">Next &rarr;</button>
    <button id="play">Play</button><button id="all">Show all</button>
    <span class="small" id="pos"></span>
  </div>
</div>

<div class="panel" id="caseBox" hidden><div class="lbl">Case</div><div class="case" id="caseText"></div></div>
<div class="panel" id="trackBox" hidden><div class="lbl">Who leads, by round (orange = changed position)</div>
<table class="tracker" id="tracker"></table></div>
<div id="out"></div>
<div id="status" class="wait" hidden></div>
</div>
<script>
const DEMO=__DEMO__;
const $=id=>document.getElementById(id);
const STAGES=[["round1","Round 1 · Independent opinions"],["round2","Round 2 · Blind cross-examination"],["round3","Round 3 · Commitment"],["summary","Note-taker summary"]];
let steps=[], shown=0, live=false, timer=null, mode="replay";
const esc=s=>String(s??"").replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const COLORS={};let nc=0;
function label(t){return String(t||"?").split(/\s[–—-]\s|[:;(,]/)[0].trim()}
function color(l){const k=l.toLowerCase().split(/\s+/)[0];if(!(k in COLORS))COLORS[k]="var(--c"+(nc++%6)+")";return COLORS[k]}
function lead(st){const d=st.data||{};if(st.stage==="round3")return label(d.leading_answer);
  const h=(d.hypotheses||[])[0];return h?label(h.answer):null}
function chip(l){return `<span class="chip" style="color:${color(l)}">${esc(l)}</span>`}
function listify(v){if(Array.isArray(v))return v.length?"<ul>"+v.map(x=>"<li>"+esc(typeof x==="object"?Object.values(x).join(" — "):x)+"</li>").join("")+"</ul>":"<i>none</i>";return esc(v||"—")}
function field(name,v,cls){return v===undefined||v===""?"":`<div class="lbl">${name}</div><div class="small ${cls||""}">${typeof v==="string"?esc(v):listify(v)}</div>`}
function hyps(hs){return (hs||[]).map((h,i)=>`<div class="hyp"><b>${i+1}. ${esc(h.answer)}</b>
 <div class="small for">+ ${esc(h.for)}</div><div class="small ag">− ${esc(h.against)}</div></div>`).join("")}
function body(st){const d=st.data||{};
 if(st.stage==="round1")return hyps(d.hypotheses)+field("Not explained by top pick",d.unexplained_by_top)+field("Would change my mind",d.would_change_if);
 if(st.stage==="round2")return field("Most discriminating facts",d.discriminating_facts)+field("Decisive missing information",d.decisive_information)+
   field("Critique of colleagues",d.critique_of_colleagues)+`<div class="lbl">Re-ranked</div>`+hyps(d.hypotheses)+field("What changed",d.what_changed);
 if(st.stage==="round3")return `<div class="lbl">Leading answer</div><div>${chip(label(d.leading_answer))} <span class="small">${esc(d.leading_answer)}</span></div>`+
   field("Changed since round 1",d.changed_since_round1)+field("New argument",d.new_argument)+field("Not settled",d.not_settled)+
   field("Points set aside",(d.points_set_aside||[]).map(p=>p.point+" — because: "+p.why))+field("Answer settled?",String(d.answer_settled))+field("Reason",d.reason);
 return "";}
function summaryHtml(st){const d=st.data||{};
 return `<div class="dr" style="grid-column:1/-1"><h3>Note-taker</h3><div class="model">${esc(st.model)}</div>`+
  field("Agreed",d.agreed)+field("Disagreed",d.disagreed)+field("Flagged but dismissed",d.flagged_but_dismissed)+
  field("What would make all of them wrong",d.what_would_make_all_wrong)+field("Check yourself",d.check_yourself)+field("Bottom line",d.bottom_line)+`</div>`}
function render(){
  const out=$("out");out.innerHTML="";const vis=steps.slice(0,shown);
  for(const [key,title] of STAGES){const ss=vis.filter(s=>s.stage===key);if(!ss.length)continue;
    out.insertAdjacentHTML("beforeend",`<div class="stage">${title}</div><div class="grid" id="g_${key}"></div>`);
    const g=$("g_"+key);
    for(const s of ss){g.insertAdjacentHTML("beforeend",key==="summary"?summaryHtml(s):
      `<div class="dr"><h3>${esc(s.doctor)}</h3><div class="model">${esc(s.model)}</div>${body(s)}</div>`)}}
  // tracker
  const docs=[...new Set(vis.filter(s=>s.stage!=="summary").map(s=>s.doctor))];
  $("trackBox").hidden=!docs.length;
  let h="<tr><th></th><th>Round 1</th><th>Round 2</th><th>Round 3</th></tr>";
  for(const d of docs){let prev=null;h+=`<tr><td><b>${esc(d)}</b></td>`;
    for(const r of ["round1","round2","round3"]){const s=vis.find(x=>x.doctor===d&&x.stage===r);
      if(!s){h+="<td>—</td>";continue}const l=lead(s)||"?";
      const fl=prev&&prev.toLowerCase().split(/\s+/)[0]!==l.toLowerCase().split(/\s+/)[0];
      h+=`<td><span class="${fl?"flip":""}">${chip(l)}</span>${fl?'<span class="flipmark">changed</span>':""}</td>`;prev=l}
    h+="</tr>"}
  $("tracker").innerHTML=h;
  const total=steps.length;$("pos").textContent=live?`${shown} steps received`:`step ${shown} / ${total}`;
  $("prev").disabled=live||shown<=0;$("next").disabled=live||shown>=total;
  window.scrollTo({top:document.body.scrollHeight,behavior:"smooth"});
}
function expectNext(){ // what the viewer is waiting for
  const n=steps.length,docs=["Doctor 1","Doctor 2","Doctor 3"];
  if(n<9){const r=Math.floor(n/3)+1;return `Round ${r}: waiting for ${docs[n%3]} (each doctor works separately)`}
  return n===9?"Note-taker is writing the summary":"Finishing";}
function load(data){stop();live=false;steps=data.steps||[];shown=0;
  $("caseText").textContent=data.case||"";$("caseBox").hidden=false;$("ctrl").hidden=false;$("status").hidden=true;
  if(data.case)$("case").value=data.case;render();}
function stop(){if(timer){clearInterval(timer);timer=null;$("play").textContent="Play"}}
$("next").onclick=()=>{if(shown<steps.length){shown++;render()}};
$("prev").onclick=()=>{if(shown>0){shown--;render()}};
$("all").onclick=()=>{stop();shown=steps.length;render()};
$("play").onclick=()=>{if(timer){stop();return}if(shown>=steps.length)shown=0;$("play").textContent="Pause";
  timer=setInterval(()=>{if(shown>=steps.length){stop();return}shown++;render()},2200);};
$("f").onchange=e=>{const f=e.target.files[0];if(!f)return;const r=new FileReader();
  r.onload=()=>{try{load(JSON.parse(r.result))}catch(x){alert("Not a valid consult JSON")}};r.readAsText(f);};
$("saved").onchange=async e=>{if(!e.target.value)return;load(await (await fetch("/file/"+e.target.value)).json())};
fetch("/saved").then(r=>r.json()).then(l=>{for(const n of l)$("saved").insertAdjacentHTML("beforeend",`<option>${n}</option>`)});
if(DEMO)$("demoNote").textContent="Demo mode: replays last_consult.json slowly, no API calls.";
$("go").onclick=async()=>{
  const c=$("case").value.trim();if(!c){alert("Write a case first");return}
  stop();steps=[];shown=0;live=true;$("go").disabled=true;$("ctrl").hidden=true;
  $("caseText").textContent=c;$("caseBox").hidden=false;$("out").innerHTML="";render();
  $("status").hidden=false;$("status").innerHTML=`<span class="dots">${expectNext()}</span>`;
  try{
    const res=await fetch("/run",{method:"POST",body:JSON.stringify({case:c})});
    if(!res.ok){throw new Error(await res.text())}
    const rd=res.body.getReader(),dec=new TextDecoder();let buf="";
    for(;;){const {done,value}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});
      let i;while((i=buf.indexOf("\n\n"))>=0){const ev=buf.slice(0,i);buf=buf.slice(i+2);
        const m=/event: (\w+)\ndata: (.*)/s.exec(ev);if(!m)continue;const p=JSON.parse(m[2]);
        if(m[1]==="step"){steps.push(p);shown=steps.length;render();$("status").innerHTML=`<span class="dots">${expectNext()}</span>`}
        else if(m[1]==="error"){$("status").innerHTML=`<span class="err">${esc(p.message)}</span>`}
        else{$("status").hidden=true}}}
  }catch(e){$("status").hidden=false;$("status").innerHTML=`<span class="err">${esc(e.message)}</span>`}
  live=false;$("go").disabled=false;$("ctrl").hidden=false;render();
};
</script></body></html>
"""

if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    url = f"http://127.0.0.1:{PORT}"
    print(f"Live Debate Show running at {url}  ({'demo' if DEMO else 'live'} mode)  - Ctrl+C to stop")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    srv.serve_forever()
