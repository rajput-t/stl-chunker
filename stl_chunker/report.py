"""The assembly page: exploded 3D view, print list and joining order. One file, works offline."""
import base64
import html
import json
from pathlib import Path

import numpy as np

from .mesh import arrays, dims


def clock(seconds):
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


def _light(part):
    tolerance = float(dims(part).max()) / 1000
    while part.num_tri() > 6000 and tolerance < 6:
        part = part.simplify(tolerance)
        tolerance *= 1.6
    v, f = arrays(part)
    return v[f].reshape(-1, 3).astype(np.float32)


def write(path, data, parts):
    e = html.escape
    tris = [_light(p) for p in parts]
    packed = base64.b64encode(np.concatenate(tris).tobytes()).decode()
    label = lambda i: f"part_{i + 1:02d}"
    group = lambda g: " + ".join(label(i) for i in g)
    sliced = [r for r in data["parts"] if "seconds" in r]
    rows = "".join(
        f"<tr data-part='{-1 if r['name'].startswith('dowels') else i}'><td><button class=pick>{r['name']}</button></td>"
        f"<td>{' x '.join(f'{s:.0f}' for s in r['size'])}</td><td>{r['side']}</td>"
        f"<td>{clock(r['seconds']) if 'seconds' in r else 'not sliced'}</td>"
        f"<td>{format(r['grams'], '.0f') + ' g' if 'grams' in r else '-'}</td>"
        f"<td class=b>{e('; '.join(r['warn'])) or 'none'}</td></tr>" for i, r in enumerate(data["parts"]))
    names = {"x": ("left", "right"), "y": ("front", "back"), "z": ("lower", "upper")}
    items = "".join(
        f"<li><p>Join the {names[s['axis']][0]} side (<b>{'</b> and <b>'.join(group(g) for g in s['low'])}</b>) "
        f"to the {names[s['axis']][1]} side (<b>{'</b> and <b>'.join(group(g) for g in s['high'])}</b>), "
        f"with {s['dowels']} dowels.</p></li>" for s in data["steps"])
    total = (f"{clock(sum(r['seconds'] for r in sliced))} of printing and "
             f"{sum(r['grams'] for r in sliced) / 1000:.2f} kg of filament" if sliced else "not sliced yet")
    c = data["cura"]
    dowels = " and ".join(f"{n} of {d:g} mm diameter, {l:g} mm long" for d, l, n in data["dowels"]) or "none"
    size = " x ".join(f"{s:.0f}" for s in data["size"])
    worst = max((s["stress"] for s in data["steps"]), default=0)
    page = PAGE
    for key, value in {
        "TITLE": e(data["model"]), "SIZE": size, "COUNT": len(parts), "TOTAL": total, "ROWS": rows,
        "STEPS": items or "<li><p>The model fits in one piece, so there is nothing to join.</p></li>",
        "DOWELS": dowels, "WORST": f"{worst:.2f}",
        "WATCH": '<p><a href="watch.html">Watch it print</a></p>' if data.get("watch") else "",
        "NOTES": "".join(f"<li class=b>{e(n)}</li>" for n in data["notes"]),
        "CURA": e(f"{data['printer']}: {c['layer_height']:g} mm layers, {c['infill_sparse_density']:g}% "
                  f"{c['infill_pattern']} infill, {c['wall_line_count']} walls, "
                  f"{c['material_print_temperature']:g}/{c['material_bed_temperature']:g} °C"),
        "DATA": packed, "LENGTHS": json.dumps([len(t) for t in tris])}.items():
        page = page.replace(f"[[{key}]]", str(value))
    Path(path).write_text(page, encoding="utf-8")


PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Assembly: [[TITLE]]</title>
<style>
:root{--bg:#f6f7f8;--ink:#1c2126;--dim:#59636d;--line:#d3d9de;--panel:#fff;--mark:#a34400}
[data-theme=dark]{--bg:#15191d;--ink:#e6eaed;--dim:#9ba7b1;--line:#323b43;--panel:#1d2328;--mark:#ffa566;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 "Segoe UI",system-ui,sans-serif}
main{max-width:980px;margin:auto;padding:24px 16px 64px}h1{font-size:1.7rem;line-height:1.25;margin:16px 0 4px}h2{font-size:1.2rem;margin:36px 0 8px}
nav{display:flex;gap:8px;justify-content:flex-end}button{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px 12px;cursor:pointer}
button[aria-pressed=true]{border-color:var(--mark);color:var(--mark)}button:focus-visible,canvas:focus-visible{outline:2px solid var(--mark);outline-offset:2px}
canvas{display:block;width:100%;height:min(60vh,520px);background:var(--panel);border:1px solid var(--line);border-radius:8px;cursor:grab;touch-action:none}
label{display:flex;gap:12px;align-items:center;margin:10px 0;color:var(--dim)}input{flex:1;accent-color:var(--mark)}
.wide{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
td:last-child{white-space:normal;min-width:150px}th{color:var(--dim);font-weight:600}.pick{padding:2px 9px}tr.on td{background:color-mix(in srgb,var(--mark) 14%,transparent)}li{margin:6px 0}a{color:var(--mark)}p{margin:8px 0}
.view nav,.view h1,.view h2,.view p,.view .wide,.view ol,.view ul{display:none}.view main{max-width:none;padding:0 12px}.view canvas{height:calc(100vh - 56px);border:0;background:none}
</style><script>if(location.hash=="#view")document.documentElement.className="view"</script></head><body><main>
<nav><button id="bionic" aria-pressed="false">Bionic reading</button><button id="dark" aria-pressed="true">Dark mode</button></nav>
<h1>[[TITLE]]</h1><p>[[SIZE]] mm, in [[COUNT]] parts: [[TOTAL]].</p>[[WATCH]]
<canvas id="view" tabindex="0" aria-label="Exploded 3D view of the parts. Drag to turn."></canvas>
<label>Pull apart <input id="gap" type="range" min="0" max="100" value="45"></label>
<h2>Parts to print</h2><p>Choose a part to find it in the view. The STL files are already turned the right way up. Do not rotate them.</p>
<div class="wide"><table><thead><tr><th>Part</th><th>Size, mm</th><th>Side on the bed</th><th>Time</th><th>Filament</th><th>Watch for</th></tr></thead><tbody>[[ROWS]]</tbody></table></div>
<h2>Joining order</h2><p>Print the dowels and one small part first, and check that a dowel slides in snugly. Then follow the steps in order. Each step closes along one straight line, so nothing gets trapped. Dry fit, then glue the faces and the dowels.</p>
<ol>[[STEPS]]</ol>
<h2>Details</h2><ul>
<li class="b">Dowels needed: [[DOWELS]]. The dowel plates include spares.</li>
<li class="b">Highest estimated bending load on any joint: [[WORST]] MPa, if that section hung sideways under its own weight. This is a rough comparison figure. It does not cover loads you put on the finished object.</li>
<li>[[CURA]]</li>[[NOTES]]</ul></main>
<script>
const $=q=>document.querySelector(q),root=document.documentElement;
const store={get(k){try{return localStorage.getItem(k)}catch{return null}},set(k,v){try{localStorage.setItem(k,v)}catch{}}};
// Bionic reading: bold the first part of each word; numbers, headings and file names stay as they are.
const plain=new Map();
function bionic(on){
  const all=[...document.querySelectorAll("p,li,label,.b")].filter(x=>!x.querySelector("p,li"));
  const at=all.find(x=>x.getBoundingClientRect().bottom>0),top=at&&at.getBoundingClientRect().top;
  for(const el of all){
    if(on&&!plain.has(el)){
      const walk=document.createTreeWalker(el,NodeFilter.SHOW_TEXT),nodes=[];while(walk.nextNode())nodes.push(walk.currentNode);
      const made=[];
      for(const n of nodes){ if(n.parentElement.closest("b,button"))continue;
        const span=document.createElement("span");
        for(const t of n.data.split(/(\s+)/)){const m=/^([^A-Za-z]*)([A-Za-z']+)(.*)$/.exec(t);
          if(!m||/[\d_]/.test(t)){span.append(t);continue}
          const k=Math.ceil(m[2].length*.45),b=document.createElement("strong");b.textContent=m[2].slice(0,k);span.append(m[1],b,m[2].slice(k)+m[3])}
        made.push([span,n]);n.replaceWith(span)}
      plain.set(el,made)
    }else if(!on&&plain.has(el)){for(const[s,n]of plain.get(el))s.replaceWith(n);plain.delete(el)}}
  if(at)scrollBy(0,at.getBoundingClientRect().top-top);
  $("#bionic").setAttribute("aria-pressed",on);store.set("bionic",on?1:0)}
function dark(on){root.dataset.theme=on?"dark":"light";$("#dark").setAttribute("aria-pressed",on);store.set("dark",on?1:0);draw&&draw()}
let draw=null;
$("#bionic").onclick=()=>bionic($("#bionic").getAttribute("aria-pressed")!="true");
$("#dark").onclick=()=>dark(root.dataset.theme!="dark");
// Exploded view
(function(){
  const cv=$("#view"),gl=cv.getContext("webgl",{antialias:true});if(!gl){cv.replaceWith("The 3D view needs WebGL.");return}
  const raw=Uint8Array.from(atob("[[DATA]]"),c=>c.charCodeAt(0)),P=new Float32Array(raw.buffer),L=[[LENGTHS]];
  const N=new Float32Array(P.length);let lo=[1e9,1e9,1e9],hi=[-1e9,-1e9,-1e9];
  for(let i=0;i<P.length;i+=9){const a=[P[i+3]-P[i],P[i+4]-P[i+1],P[i+5]-P[i+2]],b=[P[i+6]-P[i],P[i+7]-P[i+1],P[i+8]-P[i+2]];
    const n=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],l=Math.hypot(...n)||1;
    for(let k=0;k<9;k++){N[i+k]=n[k%3]/l;lo[k%3]=Math.min(lo[k%3],P[i+k]);hi[k%3]=Math.max(hi[k%3],P[i+k])}}
  const mid=lo.map((v,i)=>(v+hi[i])/2),R=Math.hypot(...lo.map((v,i)=>hi[i]-v))/2;
  let s=0;const parts=L.map((n,i)=>{let a=[1e9,1e9,1e9],b=[-1e9,-1e9,-1e9];for(let k=s*3;k<(s+n)*3;k++){a[k%3]=Math.min(a[k%3],P[k]);b[k%3]=Math.max(b[k%3],P[k])}
    const h=(i*.618034)%1*6.2832,o={start:s,n,off:a.map((v,k)=>(v+b[k])/2-mid[k]),col:[0,2.09,4.19].map(p=>.62+.2*Math.cos(h+p))};s+=n;return o});
  const sh=(t,c)=>{const x=gl.createShader(t);gl.shaderSource(x,c);gl.compileShader(x);return x},pr=gl.createProgram();
  gl.attachShader(pr,sh(gl.VERTEX_SHADER,"attribute vec3 p,n;uniform mat3 r;uniform vec3 o,m;uniform vec2 s;varying float l;void main(){vec3 q=r*(p+o-m);vec3 k=r*n;l=.45+.55*abs(dot(k,normalize(vec3(.3,.5,.8))));gl_Position=vec4(q.x*s.x,q.y*s.y,-q.z*s.y*.2,1.);}"));
  gl.attachShader(pr,sh(gl.FRAGMENT_SHADER,"precision mediump float;varying float l;uniform vec3 c;void main(){gl_FragColor=vec4(c*l,1.);}"));
  gl.linkProgram(pr);gl.useProgram(pr);[["p",P],["n",N]].forEach(([k,d])=>{gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,d,gl.STATIC_DRAW);const a=gl.getAttribLocation(pr,k);gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,3,gl.FLOAT,false,0,0)});
  const U=k=>gl.getUniformLocation(pr,k);let yaw=.6,tilt=.45,zoom=1,chosen=-1;gl.enable(gl.DEPTH_TEST);
  draw=()=>{const d=devicePixelRatio||1,w=cv.clientWidth*d,h=cv.clientHeight*d;if(cv.width!=w||cv.height!=h){cv.width=w;cv.height=h}
    gl.viewport(0,0,w,h);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    const g=$("#gap").value/100,c=Math.cos(yaw),s=Math.sin(yaw),C=Math.cos(tilt),S=Math.sin(tilt),k=zoom*.95/(R*(1+g));
    gl.uniformMatrix3fv(U("r"),false,[c,s*S,-s*C, -s,c*S,-c*C, 0,C,S]);
    gl.uniform3fv(U("m"),mid);gl.uniform2f(U("s"),k*Math.min(1,h/w),k*Math.min(1,w/h));
    parts.forEach((p,i)=>{gl.uniform3fv(U("o"),p.off.map(v=>v*g));gl.uniform3fv(U("c"),chosen<0||chosen==i?p.col:p.col.map(()=>.36));gl.drawArrays(gl.TRIANGLES,p.start,p.n)})};
  let drag=null;cv.onpointerdown=e=>{drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)};cv.onpointerup=()=>drag=null;
  cv.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.008;tilt=Math.max(-1.5,Math.min(1.5,tilt+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY];draw()};
  cv.onkeydown=e=>{const m={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,-.1],ArrowDown:[0,.1]}[e.key];if(m){e.preventDefault();yaw+=m[0];tilt+=m[1];draw()}};
  cv.addEventListener("wheel",e=>{if(!e.ctrlKey)return;e.preventDefault();zoom=Math.max(.5,Math.min(6,zoom*Math.exp(-e.deltaY*.002)));draw()},{passive:false});
  $("#gap").oninput=draw;new ResizeObserver(draw).observe(cv);
  document.querySelectorAll("tr[data-part]").forEach(t=>t.querySelector("button").onclick=()=>{const i=+t.dataset.part;chosen=chosen==i?-1:i;document.querySelectorAll("tr.on").forEach(x=>x.classList.remove("on"));if(chosen>=0)t.classList.add("on");draw()});
})();
dark(store.get("dark")!=="0");if(store.get("bionic")==="1")bionic(true);
</script></body></html>
"""
