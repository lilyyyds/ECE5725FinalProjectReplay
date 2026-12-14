"""Compare two Fused runs on the original camera clock, offline."""
import argparse
import json
from pathlib import Path

import numpy as np

from .paper import take


def recording(folder):
    result = take(folder)
    with np.load(folder/'fused/video_timing.npz') as z:
        t = z['reveal_times']
        y,x = np.nonzero(np.isfinite(t))
        result['offset'] = float(t[y,x].min())*1000-250
        result['start'] = result['offset']+250
        result['end'] = result['offset']+result['duration']
        result['nib'] = [[round(t*1000,2),round(u-x.min(),1),round(v-y.min(),1)]
                         for t,u,v,_ in z.get('nib_path',[])]
    tip_path = folder/'fused/tip.csv'
    tip = np.loadtxt(tip_path,delimiter=',',skiprows=1) if tip_path.exists() else np.empty((0,7))
    result['tip'] = [[round(t*1000,2),round(u-x.min(),1),round(v-y.min(),1),int(state)]
                     for t,u,v,state in tip[:,[0,4,5,6]] if np.isfinite([u,v]).all()]
    result.pop('transcript',None)
    return result


def export(previous, current, output):
    items = []
    for folder in sorted(current.iterdir()):
        if not (folder/'fused/tip.csv').exists():
            continue
        before,after = recording(previous/folder.name),recording(folder)
        meta = json.loads((folder/'quality.json').read_text())['fusion']
        marks = []
        if meta.get('segment_matches'):
            marks = [[meta['start_s'],'First stroke']]
            for e in meta['segment_matches']:
                x,y = np.subtract(e['target'],e['origin'])
                if abs(x)>max(18,3*abs(y)):
                    marks.append([e['start_s'],'Horizontal stroke'])
        for key,label in [('contact_bridges','Contact'),('retraces','Retrace'),('loop_overlaps','Loop overlap')]:
            marks.extend([r['start_s'],label] for r in meta.get(key,[]))
        marks.extend([r['start_s'],r['kind'].replace('_',' ').title()]
                     for r in meta.get('local_passes',[]))
        marks.extend([a,'Line change'] for a,b in meta.get('line_transfers_s',[]))
        marks.extend([r['start_s'],r['kind'].replace('_',' ').title()]
                     for r in meta.get('path_votes',[]) if r.get('changed') and 'start_s' in r)
        marks.extend([(r['start']+after['offset'])/1000,r['label']]
                     for r in after['turns'] if 'label' in r)
        items.append(dict(name=folder.name,versions=[before,after],marks=sorted(marks)))
    if not items:
        raise ValueError('No paired sensor replays')
    payload = json.dumps(items,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    output.write_text(PAGE.replace('__DATA__',payload),encoding='utf-8')


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stroke review</title>
<style>
body{background:#f1f4f5;color:#19313c;font:16px system-ui;margin:auto;max-width:1180px;padding:4vw}
h1{letter-spacing:-.04em;margin:0}p{color:#526673}nav,footer{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:16px 0}
button,select{cursor:pointer;color:inherit;background:white;font:inherit;padding:8px 14px;border:1px solid #c5d2d7;border-radius:9px}
.active,#play{background:#0b706a;color:white}main{display:grid;grid-template-columns:1fr 1fr;gap:15px}
article{min-width:0;background:white;padding:18px;border-radius:14px}canvas{width:100%;height:clamp(200px,34vh,400px);display:block}
input{accent-color:#0b706a}#seek{flex:1;min-width:130px}output{font-variant-numeric:tabular-nums}
#marks button{font-size:14px}label{cursor:pointer}@media(max-width:650px){main{grid-template-columns:1fr}canvas{height:22vh}}
</style>
<h1>Stroke review</h1><p>Same recording, same camera clock. Select a moment to inspect the motion in slow playback.</p>
<nav id="tabs"></nav>
<main><article>Previous<canvas></canvas></article><article>Updated<canvas></canvas></article></main>
<footer><button id="play">Play</button><button id="reset">Restart</button>
<input type="range" id="seek" step="1" aria-label="Camera time"><output id="time"></output>
<select id="rate" aria-label="Speed"><option value=".1">0.1×</option><option value=".25">0.25×</option>
<option value=".5" selected>0.5×</option><option value="1">1×</option></select></footer>
<label><input type="checkbox" id="overlay"> Motion overlay</label>
<p>Blue follows scheduled ink. The sensor estimate is green for writing, orange for uncertain contact and gray for travel. Both positions are inferred.</p>
<nav id="marks"></nav>
<script>
const records=__DATA__, $=s=>document.getElementById(s),seek=$('seek'),views=[...document.querySelectorAll('canvas')];
let item,now,playing=false,last=0;
function draw(c,v){
 const w=v.width,h=v.height,ctx=c.getContext('2d'),k=Math.min(c.width/(w+42),c.height/(h+42));
 ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,c.width,c.height);
 ctx.setTransform(k,0,0,k,(c.width-w*k)/2,(c.height-h*k)/2);
 const im=v.ctx.createImageData(w,h),dt=now-v.offset;
 for(const [t,i,a] of v.pixels){
  if(t>dt)break;
  im.data.set([23,34,49,a],4*i);
 }
 for(const [i,t,part] of v.returns)if(t>dt)im.data[4*i+3]*=part/255;
 v.ctx.putImageData(im,0,0);ctx.drawImage(v.layer,0,0);
 if(!$('overlay').checked)return;
 for(const path of [v.nib,v.tip]){
  for(const [t,x,y,state] of path){
   if(t>now)break;
   if(t<now-115)continue;
   ctx.fillStyle=state===undefined?'#1769ed':state===1?'#019665':state===0?'#818992':'#ed8300';
   ctx.globalAlpha=(1-(now-t)/115)*.85;ctx.beginPath();ctx.arc(x,y,state===undefined?2.8:2,0,7);ctx.fill();
  }
 }
 ctx.globalAlpha=1;
}
function render(){seek.value=now;$('time').value=(now/1000).toFixed(3)+' s';views.forEach((v,i)=>draw(v,item.versions[i]))}
function start(run){playing=run;last=performance.now();$('play').textContent=run?'Pause':'Play'}
function select(r){
 item=r;start(false);seek.min=Math.floor(Math.min(...r.versions.map(v=>v.start))-220);
 seek.max=Math.ceil(Math.max(...r.versions.map(v=>v.end))+350);now=+seek.min;
 for(const v of r.versions){
  v.layer=document.createElement('canvas');v.layer.width=v.width;v.layer.height=v.height;v.ctx=v.layer.getContext('2d');
 }
 [...$('tabs').children].forEach((b,i)=>b.classList.toggle('active',records[i]===r));
 $('marks').replaceChildren();
 for(const [t,label] of r.marks){
  const b=document.createElement('button');b.textContent=label+' · '+t.toFixed(2)+' s';
  b.onclick=()=>{now=Math.max(+seek.min,t*1000-160);$('rate').value='.25';start(true);render()};$('marks').append(b);
 }
 render()
}
for(const r of records){
 const b=document.createElement('button');b.textContent=r.name;b.onclick=()=>select(r);$('tabs').append(b)
}
function resize(){for(const c of views){c.width=c.clientWidth*2;c.height=c.clientHeight*2}if(item)render()}
window.onresize=resize;resize();select(records.at(-1));
$('play').onclick=()=>{if(now>=+seek.max)now=+seek.min;start(!playing)};
$('reset').onclick=()=>{now=+seek.min;start(true)};
seek.oninput=()=>{start(false);now=+seek.value;render()};$('overlay').onchange=render;
function tick(t){if(playing){now=Math.min(+seek.max,now+Math.max(0,t-last)*Number($('rate').value));last=t;render();if(now>=+seek.max)start(false)}requestAnimationFrame(tick)}
requestAnimationFrame(tick);
</script></html>"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous',type=Path)
    parser.add_argument('current',type=Path)
    args = parser.parse_args()
    export(args.previous,args.current,args.current/'Compare.html')
