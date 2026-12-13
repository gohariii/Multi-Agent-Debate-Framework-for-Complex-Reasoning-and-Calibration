"""Second-opinion viewer for consult.py (simple version).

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
            self._send(200, PAGE.replace("__DEMO__NOTE__", " (demo mode: replays a saved run)" if DEMO else "").replace("__DEMO__", "true" if DEMO else "false"), "text/html; charset=utf-8")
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
<title>Consilium AI Panel</title>
<style>
body{margin:0;background:#fafaf8;color:#1f1f1c;font:16px/1.6 system-ui,Segoe UI,Roboto,sans-serif}
.wrap{max-width:800px;margin:0 auto;padding:22px 16px 80px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:30px 0 8px;padding-bottom:4px;border-bottom:2px solid #e6e4dc}
textarea{width:100%;height:90px;border:1px solid #d8d6cc;border-radius:8px;padding:10px;font:inherit;box-sizing:border-box}
button,select{font:inherit;font-size:14px;border:1px solid #d8d6cc;background:#fff;border-radius:8px;padding:6px 12px;cursor:pointer}
button.go{background:#2f5d8a;color:#fff;border-color:#2f5d8a}button:disabled{opacity:.45}
.row{display:flex;gap:8px;margin-top:8px;flex-wrap:wrap}.grow{flex:1}
.box{background:#fff;border:1px solid #e6e4dc;border-radius:10px;padding:12px;white-space:pre-wrap}
.doc{border-left:4px solid #9aa;padding:2px 12px;margin:12px 0}.m{color:#6f6e68;font-size:14px}
.cite{font-size:13px;color:#1d3b5c;background:#eaf1fb;padding:4px 8px;margin:4px 0;border-radius:4px}
.src{margin:8px 0}.err{color:#b42318;font-weight:600}.wait{color:#6f6e68;font-style:italic}
p{margin:6px 0}
</style></head><body><div class="wrap">
<h1>Consilium AI Panel</h1>
<div class="m">Write the case and the question, then start.__DEMO__NOTE__</div>
<textarea id="case" placeholder="Case + question..."></textarea>
<div class="row"><button class="go" id="go">Start</button><span class="grow"></span>
<select id="saved"><option value="">Open a saved run...</option></select></div>
<div id="out"></div><div id="status" class="wait"></div>
</div><script>
const DEMO=__DEMO__;
const $=id=>document.getElementById(id);
const esc=s=>String(s??"").replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const STOP=new Set("a an and are as at be been but by for from had has have he her his how in into is it its of on or our she that the their them there these they this those to was we were what when where which who why with you your patient case present presents presented history year years old male female man woman show shows reported".split(" "));
function words(t){const seen=new Set(),o=[];for(const w of (String(t).toLowerCase().match(/[a-z][a-z0-9-]{2,}/g)||[])){if(STOP.has(w)||seen.has(w))continue;seen.add(w);o.push(w)}return o.slice(0,12)}
let steps=[],sources=[],caseText="";
const cites=d=>(d.source_citations||[]).map(c=>`<div class="cite"><b>${esc(c.source_id)}</b> “${esc(c.quote)}”</div>`).join("");
const hyp=d=>(d.hypotheses||[]).map(h=>`<p><b>${esc(h.answer)}</b>: for: ${esc(h.for)}. Against: ${esc(h.against)}</p>`).join("");
const R={
 round1:d=>hyp(d)+`<p class="m">Not explained by the top answer: ${esc(d.unexplained_by_top)}</p>`+cites(d),
 round2:d=>`<p>${esc(d.critique_of_colleagues)}</p><p class="m">Missing fact that would decide: ${esc(d.decisive_information)}</p>`+cites(d),
 round3:d=>`<p><b>${esc(d.leading_answer)}</b></p><p>${esc(d.reason)}</p><p class="m">Not settled: ${esc(d.not_settled)}</p>`+cites(d)};
const TITLES={round1:"Round 1: each doctor alone, top possibilities",round2:"Round 2: they read each other (no names)",round3:"Round 3: final answer"};
const li=a=>(a||[]).map(x=>`<li>${esc(x)}</li>`).join("");
function render(){
 let h=`<h2>1. Case</h2><div class="box">${esc(caseText)}</div>`;
 if(sources.length||steps.length){
  h+=`<h2>2. Search</h2><p class="m">Key words from the case: ${esc(words(caseText).join(", "))}</p>`;
  h+=sources.slice(0,4).map(s=>`<div class="src"><b>${esc(s.id)}</b> ${esc(s.title)}<div class="m">${esc(s.source||"")} ${esc(s.url||"")}</div></div>`).join("")||`<p class="m">No articles found.</p>`}
 for(const r of ["round1","round2","round3"]){const ss=steps.filter(s=>s.stage===r);if(!ss.length)continue;
  h+=`<h2>${TITLES[r]}</h2>`+ss.map(s=>`<div class="doc"><b>${esc(s.doctor)}</b>${R[r](s.data||{})}</div>`).join("")}
 const sm=steps.find(s=>s.stage==="summary");
 if(sm){const S=sm.data||{};
  h+=`<h2>Summary</h2><b>They agree on</b><ul>${li(S.agreed)}</ul><b>They disagree on</b><ul>${li(S.disagreed)}</ul>
  <b>What would make all of them wrong</b><p>${esc(S.what_would_make_all_wrong)}</p>
  <p class="m">Full agreement is not proof they are right. Check the points above yourself.</p>`}
 $("out").innerHTML=h}
function load(d){steps=d.steps||[];sources=d.sources||[];caseText=d.case||"";$("case").value=caseText;$("status").textContent="";render()}
$("saved").onchange=async e=>{if(e.target.value)load(await (await fetch("/file/"+e.target.value)).json())};
fetch("/saved").then(r=>r.json()).then(l=>{for(const n of l)$("saved").insertAdjacentHTML("beforeend",`<option>${n}</option>`)});
const NEXT=n=>n<9?`Round ${Math.floor(n/3)+1}: waiting for Doctor ${n%3+1}`:n===9?"Writing the summary":"Finishing";
$("go").onclick=async()=>{
 const c=$("case").value.trim();if(!c){alert("Write a case first");return}
 steps=[];sources=[];caseText=c;$("go").disabled=true;render();$("status").textContent="Searching for articles...";
 try{
  const res=await fetch("/run",{method:"POST",body:JSON.stringify({case:c})});
  if(!res.ok)throw new Error(await res.text());
  const rd=res.body.getReader(),dec=new TextDecoder();let buf="";
  for(;;){const {done,value}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});
   let i;while((i=buf.indexOf("\n\n"))>=0){const ev=buf.slice(0,i);buf=buf.slice(i+2);
    const m=/event: (\w+)\ndata: (.*)/s.exec(ev);if(!m)continue;const p=JSON.parse(m[2]);
    if(m[1]==="step"&&p.stage==="sources"){sources=p.data.sources||[];render();$("status").textContent=(Math.min(sources.length,4)||"No")+" articles found. Round 1: waiting for Doctor 1"}
    else if(m[1]==="step"){steps.push(p);render();$("status").textContent=NEXT(steps.length)}
    else if(m[1]==="error"){$("status").innerHTML=`<span class="err">${esc(p.message)}</span>`}
    else{$("status").textContent=""}}}
 }catch(e){$("status").innerHTML=`<span class="err">${esc(e.message)}</span>`}
 $("go").disabled=false};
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
