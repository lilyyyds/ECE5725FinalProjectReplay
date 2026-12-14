"""Compare consecutive camera frames, sensor estimates and the scheduled nib."""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from .paper import ink_density


def jpeg(image):
    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError('Could not encode frame')
    return 'data:image/jpeg;base64,' + base64.b64encode(data).decode()


def rows(values):
    return [[round(float(v), 5) if np.isfinite(v) else None for v in row] for row in values]


def compare(raw, result, previous_root=None):
    folder = result / 'fused'
    tip = np.loadtxt(folder/'tip.csv', delimiter=',', skiprows=1)
    led = np.genfromtxt(result/'led.csv', delimiter=',', skip_header=1, usecols=(0,1,2))
    frames = np.loadtxt(raw/'frames.csv', delimiter=',', skiprows=1, usecols=(0,1))
    if not np.array_equal(led[:,0], frames[:,1]):
        raise ValueError('Camera and LED clocks differ')
    with np.load(folder/'video_timing.npz') as layers:
        first = layers['reveal_times']
        returns = layers.get('return_times', np.full_like(first, np.inf))
        share = layers.get('first_share', np.ones_like(first))
        nib = layers['nib_path']
        diagnostics = {}
        if 'camera_index' in layers:
            valid = layers['sensor_match']
            when = layers['visible_ink']
            jump = layers['direct_change']
            diagnostics = dict(zip(layers['camera_index'],
                                   zip(layers['frame_alignment'],layers['blocked_bits'])))
    mask = np.isfinite(first)
    density = ink_density(cv2.imread(str(folder/'source.png')), mask)
    reference = None
    if previous_root:
        with np.load(previous_root/result.name/'fused/video_timing.npz') as old:
            reference = old['reveal_times']
            if not np.array_equal(np.isfinite(reference),mask):
                raise ValueError('Comparison requires identical final masks')
            old_returns = old.get('return_times',np.full_like(first,np.inf))
            old_share = old.get('first_share',np.ones_like(first))
    my,mx = np.nonzero(mask)
    video = cv2.VideoCapture(str(raw/'video.avi'))
    previous = None
    items = []
    try:
        for (index, ns), (_, x, y) in zip(frames, led):
            t = (ns-frames[0,1]) / 1e9
            if t > tip[-1,0]+.4:
                break
            ok, image = video.read()
            if not ok:
                raise ValueError(f'Missing frame {index}')
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if t >= tip[0,0]-.18:
                delta = cv2.absdiff(gray, previous if previous is not None else gray)
                page = np.where(first<=t, 255-225*density*np.where(returns<=t,1.,share), 255)
                panel = cv2.cvtColor(cv2.convertScaleAbs(delta,alpha=4),cv2.COLOR_GRAY2BGR)
                note = 'Absolute brightness change ×4'
                if index in diagnostics:
                    (dx,dy,score,aligned),bits = diagnostics[index]
                    if aligned:
                        ox,oy = mx+int(dx),my+int(dy)
                        blocked = np.unpackbits(bits)[:len(mx)].astype(bool)
                        confirmed = valid & np.isclose(when,t,rtol=0,atol=1e-6)
                        panel[oy[blocked],ox[blocked]] = (40,110,240)
                        for hit,color in [(confirmed & jump,(85,240,95)),
                                          (confirmed & ~jump,(255,210,60))]:
                            for point in zip(ox[hit],oy[hit]):
                                cv2.circle(panel,point,2,color,-1)
                        note += f' · offset {dx:+.0f}, {dy:+.0f} px'
                    else:
                        note += ' · alignment uncertain'
                before = None
                if reference is not None:
                    earlier = np.where(reference<=t,255-225*density*np.where(old_returns<=t,1.,old_share),255)
                    before = jpeg(earlier.astype('uint8'))
                items.append(dict(i=int(index), t=t, note=note, before=before, led=rows([[x,y]])[0], photo=jpeg(image),
                                  diff=jpeg(panel),
                                  page=jpeg(page.astype('uint8'))))
            previous = gray
    finally:
        video.release()
    if len(items)<2:
        raise ValueError('No adjacent frames')
    return dict(name=result.name, frames=items, tip=rows(tip[:,[0,4,5,6]]),
                nib=rows(nib[:,:3]), w=first.shape[1], h=first.shape[0])


HTML = """<!doctype html><meta charset="utf-8"><title>Stroke evidence</title>
<style>
body{max-width:1110px;margin:auto;background:#f4f4ef;color:#153532;font:15px system-ui;padding:12px}
button,select{font:inherit;border:1px solid #bdd1cb;background:white;border-radius:8px;padding:6px 12px}
button[aria-pressed=true]{background:#156357;color:white}
nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:8px 0}
main{display:grid;grid-template-columns:1fr 1fr;gap:12px}section{position:relative}
img,canvas{width:100%;display:block;border-radius:9px}canvas{position:absolute;top:0}
b{display:block;padding:4px}input{accent-color:#156357}#seek{flex:1}p{line-height:1.5}
</style>
<nav id="tabs"><strong>Stroke evidence</strong></nav>
<nav><button id="prev">←</button><button id="play">Play</button><button id="next">→</button>
<input id="seek" type="range" min="1"><output id="clock"></output></nav>
<nav><label><input id="prior" type="checkbox">Previous replay</label>
<label><input id="down" type="checkbox" checked>Contact estimate · teal</label>
<label><input id="up" type="checkbox" checked>Air estimate · orange</label>
<label><input id="mark" type="checkbox" checked>Replay nib · purple</label></nav>
<main>
<section><img id="a"><b>Previous frame</b></section>
<section><img id="b"><canvas id="cam"></canvas><b>Current frame · measured LED in lime</b></section>
<section><img id="c"><b id="note"></b></section>
<section><img id="d"><canvas id="paper"></canvas><b id="status"></b></section>
</main>
<p>On the difference image, orange marks possible obstruction on the final ink.
Green marks a direct change supported by motion. Blue marks first visibility after an uncertain interval.
The background shows raw camera change. Color markers use registered frames.</p>
<p>Use the arrow keys to step one camera frame. The difference includes hands, shadows and page motion.
The colored trails show the last 0.45 s of the mapped LED and gyroscope estimate. Gaps indicate unknown contact.
The purple dot shows the last scheduled ink update within this frame. These are estimates of pen motion and contact.</p>
<script>
const data=PAYLOAD, el=id=>document.getElementById(id);
let r,k,timer;
function stop(){clearTimeout(timer);timer=null;el('play').textContent='Play'}
function paint(i){
 k=Math.min(r.frames.length-1,Math.max(1,i));
 const f=r.frames[k],p=r.frames[k-1];
 el('seek').value=k;
 el('note').textContent=f.note;
 el('prior').disabled=!f.before;
 const prior=el('prior').checked&&f.before;
 el('clock').textContent='#'+f.i+' · '+f.t.toFixed(3)+' s';
 for(const [id,url] of Object.entries({a:p.photo,b:f.photo,c:f.diff,d:prior||f.page}))el(id).src=url;
 function layer(id){let a=el(id);a.width=r.w;a.height=r.h;return a.getContext('2d')}
 const cam=layer('cam'),ctx=layer('paper');
 function ring(c,x,y,color){c.beginPath();c.strokeStyle=color;c.lineWidth=2;c.arc(x,y,7,0,7);c.stroke()}
 if(!f.led.includes(null))ring(cam,...f.led,'#adff00');
 let last=null;
 for(const [t,x,y,s] of r.tip){
  if(t>f.t)break;
  if(t<f.t-.45)continue;
  if(x===null||y===null||s<0){last=null;continue}
  if(el(s?'down':'up').checked){
   ctx.fillStyle=s?'#008577':'#ef7124';ctx.fillRect(x-1.5,y-1.5,3,3);
   if(last&&last.s===s&&t-last.t<.06){
    ctx.beginPath();ctx.moveTo(last.x,last.y);ctx.lineTo(x,y);ctx.strokeStyle=ctx.fillStyle;ctx.lineWidth=2;ctx.stroke()
   }
  }
  last={t,x,y,s}
 }
 const state=last&&f.t-last.t<.05?(last.s?'contact':'air'):'unknown';
 el('status').textContent=(prior?'Previous':'Frame fusion')+' · '+state+' · LED '+(f.led.includes(null)?'missing':'visible');
 const n=r.nib.filter(v=>v[0]>p.t&&v[0]<=f.t).pop();
 if(!prior&&n&&el('mark').checked)ring(ctx,n[1],n[2],'#8848d5')
}
data.forEach(take=>{
 const btn=document.createElement('button');btn.textContent=take.name;
 btn.onclick=()=>{stop();r=take;el('seek').max=r.frames.length-1;paint(1);
 for(const b of document.querySelectorAll('button.take'))b.setAttribute('aria-pressed',b===btn)};
 btn.className='take';el('tabs').append(btn)
});
el('prev').onclick=()=>{stop();paint(k-1)};el('next').onclick=()=>{stop();paint(k+1)};
el('seek').oninput=e=>{stop();paint(+e.target.value)};
for(const id of ['mark','up','down','prior'])el(id).onchange=()=>paint(k);
document.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();stop();paint(k+(e.key==='ArrowLeft'?-1:1))}};
el('play').onclick=()=>{
 if(timer)return stop();
 if(k===r.frames.length-1)paint(1);
 el('play').textContent='Pause';
 function tick(){if(k===r.frames.length-1)return stop();timer=setTimeout(()=>{paint(k+1);tick()},4000*(r.frames[k+1].t-r.frames[k].t))}
 tick()
};
document.querySelector('button.take').click()
</script>"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--take', nargs=2, action='append', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--previous', type=Path)
    args = parser.parse_args()
    results = [compare(*pair,args.previous) for pair in args.take]
    payload = json.dumps(results, allow_nan=False).replace('</', '<\\/')
    args.out.write_text(HTML.replace('PAYLOAD', payload), encoding='utf8')
    print([(r['name'],len(r['frames'])-1) for r in results])
