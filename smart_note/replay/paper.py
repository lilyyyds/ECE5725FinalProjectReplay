"""Export processed Fused folders as a standalone white-paper player."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..pipeline import load_engine
from .transcript import read_text


def ink_density(image, mask):
    """Separate the faint camera halo from the dark center of a pen mark."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray,(3,3),.65)
    background = cv2.morphologyEx(gray,cv2.MORPH_CLOSE,np.ones((19,19),np.uint8))
    contrast = cv2.subtract(background,gray).astype(np.float32)
    peak = max(1.,float(np.percentile(contrast[mask],90)))
    floor = min(4.,peak*.17)
    # Normalize against nearby ink so uneven illumination does not erase light strokes.
    local = cv2.dilate(np.where(mask,contrast,0.), np.ones((9,9),np.uint8))
    scale = cv2.GaussianBlur(local,(0,0),2).clip(.55*peak,1.65*peak)
    return .93*np.clip((contrast-floor)/(scale-floor),0.,1.)**1.35


def take(folder):
    engine = load_engine(folder/'fused')
    y,x = np.nonzero(engine.mask)
    stamps = engine.reveal_times[y,x]
    if not np.isfinite(stamps).all():
        raise ValueError('Paper replay needs complete ink timing')
    crop = cv2.boundingRect(engine.mask.astype('uint8'))
    left,top,width,height = crop
    opacity = ink_density(engine.image, engine.mask)[y,x]
    ms = np.round((stamps-stamps.min())*1000,2)+250
    index = (y-top)*width+x-left
    pixels = np.column_stack((ms,index,np.rint(255*opacity)))
    returns = []
    if hasattr(engine, 'return_times'):
        repeat = np.isfinite(engine.return_times[y,x])
        seconds = engine.return_times[y[repeat],x[repeat]]
        returns = np.column_stack([index[repeat],np.round((seconds-stamps.min())*1000,2)+250,
                                   np.rint(engine.first_share[y[repeat],x[repeat]]*255)]).tolist()
    meta = json.loads((folder/'fused/video_timing.json').read_text())
    turns = [dict(start=round(1000*(r['start_s']-stamps.min()))+250,
                  end=round(1000*(r['end_s']-stamps.min()))+250)
             for r in sorted(meta.get('closed_turns',[]), key=lambda turn: turn['start_s'])]
    for cue in meta.get('crossbars',[]):
        turns.append(dict(label='Crossbar',start=round(1000*(cue['start_s']-stamps.min()))+250,
                          end=round(1000*(cue['end_s']-stamps.min()))+250))
    for decision in meta.get('path_votes',[]):
        if decision['kind']=='return' and decision['changed']:
            arc = decision['forward']
            turns.append(dict(label='Tight turn',start=round(1000*(arc['start_s']-stamps.min()))+250,
                              end=round(1000*(arc['end_s']-stamps.min()))+250))
    for cue in meta.get('joined_passes',[]):
        text = meta.get('ocr_hint') or ''
        i = cue['index']
        letter = text[i:i+1]
        label = cue['label']
        if letter:
            occurrence = str(text[:i+1].count(letter)) if text.count(letter)>1 else ''
            label = letter+occurrence+' · '+label
        turns.append(dict(label=label,start=round(1000*(cue['start_s']-stamps.min()))+250,
                          end=round(1000*(cue['end_s']-stamps.min()))+250))
    turns.append(dict(label='Ending',start=max(250,int(ms.max())-480),end=int(ms.max())))
    return dict(name=folder.name, transcript=read_text(folder), width=width, height=height, turns=turns,
                duration=max(int(ms.max()),round(1000*(engine.duration-stamps.min()))+250), returns=returns, pixels=pixels[np.argsort(ms)].tolist())


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Handwriting replay</title><style>
*{box-sizing:border-box}body{margin:0;background:#f2f3f1;color:#203937;font:15px system-ui}
main{width:min(1100px,94%);margin:5vh auto}header,footer,nav{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header{justify-content:space-between;margin-bottom:22px}h1{font-size:23px;letter-spacing:-.6px}
button,select{font:inherit;padding:9px 15px;border:1px solid #ccd5d2;background:white;color:inherit;cursor:pointer;border-radius:10px}
button[aria-pressed=true],#play{background:#145f52;color:white}
canvas{display:block;background:white;width:100%;height:clamp(275px,54vh,620px);border-radius:12px;box-shadow:0 3px 14px #15271b0b}
footer{margin-top:20px}input{flex:1;min-width:95px;accent-color:#145f52}output{font-variant-numeric:tabular-nums}
#ocr,#save{background:#145f52;color:white}
dialog{border:0;border-radius:14px;color:inherit;width:min(420px,92%);padding:22px}
dialog::backdrop{background:#14292188}h2{margin:0 0 16px;font-size:20px}
#draft{width:100%;resize:vertical;line-height:1.4;font:inherit;font-size:22px;padding:10px;border:1px solid #74948d;border-radius:8px}
#note{font-size:14px}dialog footer{justify-content:flex-end}dialog button{padding:8px 12px}
#turns{margin-top:18px}#turns:empty{display:none}
</style><main><header><h1>Handwriting replay</h1><nav id="tabs"></nav></header>
<canvas id="sheet" aria-label="Writing on blank paper"></canvas>
<footer><button id="play">Play</button><button id="reset">Clear</button>
<input id="seek" type="range" min="0" value="0" aria-label="Playback position">
<output id="clock"></output><select id="rate" aria-label="Playback speed">
<option value=".1">0.1×</option><option value=".25">0.25×</option>
<option value=".5" selected>0.5×</option><option value="1">1×</option></select><button id="ocr">OCR</button></footer>
<dialog id="editor" aria-labelledby="heading"><form id="form">
<h2 id="heading">OCR text</h2>
<textarea aria-label="Transcript" id="draft" rows="6" placeholder="Type text here"></textarea>
<p id="note" role="status">Changes are saved in this browser.</p>
<footer><button type="button" id="cancel">Cancel</button>
<button type="button" id="download">Download .txt</button>
<button id="save">Save</button></footer></form></dialog>
<footer><label for="weight">Ink weight</label><span>Fine</span><input type="range" id="weight" min="50" max="155" value="100"><span>Bold</span><button id="normal">Original setting</button></footer>
<nav id="turns"></nav></main><script>
const takes=TAKES, el=id=>document.getElementById(id), sheet=el('sheet'), ctx=sheet.getContext('2d');
const stamp=document.createElement('canvas'), pen=stamp.getContext('2d');
let r,time,limit,frame,last;
function paint(value){
 time=Math.max(0,Math.min(value,limit));
 const img=pen.createImageData(r.width,r.height);
 const weight=Number(el('weight').value)||100;
 for(const [at,index,alpha] of r.pixels){
   if(at>time)break;
   const p=index*4;
   img.data[p]=25;img.data[p+1]=33;img.data[p+2]=47;
   img.data[p+3]=255*Math.pow(alpha/255,100/weight);
 }
 for(const [index,at,part] of r.returns){
   const progress=time>=at?1:0;
   img.data[index*4+3]*=part/255+(1-part/255)*progress;
 }
 pen.putImageData(img,0,0);
 const w=sheet.width,h=sheet.height,scale=Math.min(.82*w/r.width,.68*h/r.height);
 ctx.fillStyle='white';ctx.fillRect(0,0,w,h);
 ctx.imageSmoothingEnabled=true;
 ctx.drawImage(stamp,(w-r.width*scale)/2,(h-r.height*scale)/2,r.width*scale,r.height*scale);
 el('seek').value=time;el('clock').textContent=(Math.max(0,time-250)/1000).toFixed(2)+' s';
}
function stop(){cancelAnimationFrame(frame);frame=0;el('play').textContent=time>=limit?'Replay':'Play'}
function tick(now){
 paint(time+(now-last)*Number(el('rate').value));last=now;
 if(time>=limit)stop();else frame=requestAnimationFrame(tick);
}
function play(){if(time>=limit)paint(0);last=performance.now();el('play').textContent='Pause';frame=requestAnimationFrame(tick)}
function resize(){
 sheet.width=Math.round(sheet.clientWidth*devicePixelRatio);sheet.height=Math.round(sheet.clientHeight*devicePixelRatio);paint(time);
}
function full(){limit=r.duration+20;el('seek').max=limit}
function select(i){
 r=takes[i];full();time=0;stop();stamp.width=r.width;stamp.height=r.height;resize();
 Array.from(el('tabs').children).forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
 el('turns').replaceChildren();
 r.turns.forEach(({start,end,label},n)=>{
   const b=document.createElement('button');b.textContent='Slow motion · '+(label||'Loop '+(n+1));
   b.onclick=()=>{stop();full();limit=Math.min(limit,end+55);el('rate').value='.1';paint(start-75);play()};
   el('turns').append(b);
 });
}
takes.forEach((item,i)=>{const b=document.createElement('button');b.textContent=item.name;
 b.onclick=()=>{select(i);play()};el('tabs').append(b)});
el('play').onclick=()=>{if(frame)stop();else{const ended=time>=limit;full();if(ended)paint(0);play()}};
el('seek').oninput=()=>{full();paint(+el('seek').value);stop()};
el('reset').onclick=()=>{full();paint(0);stop()};
el('weight').oninput=()=>paint(time);
el('normal').onclick=()=>{el('weight').value=100;paint(time)};
const editor=el('editor'), draft=el('draft');
let resume=false, storageKey;
el('ocr').onclick=()=>{
 resume=!!frame;stop();
 storageKey='transcript:'+location.pathname+':'+takes.indexOf(r)+':'+r.name;
 draft.value=r.transcript;
 el('note').textContent='Changes are saved in this browser.';
 try{draft.value=localStorage.getItem(storageKey)??r.transcript}
 catch{el('note').textContent='Storage unavailable. Download a copy instead.'}
 editor.showModal();draft.focus();draft.setSelectionRange(0,0);draft.scrollTop=0;
};
draft.onkeydown=e=>{
 if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();el('form').requestSubmit()}
};
el('cancel').onclick=()=>editor.close();
editor.onclose=()=>{if(resume)play()};
el('form').onsubmit=e=>{
 e.preventDefault();
 try{localStorage.setItem(storageKey,draft.value)}
 catch{el('note').textContent='Save failed. Use Download .txt to keep a copy.';return}
 editor.close();
};
el('download').onclick=()=>{
 const link=document.createElement('a');
 link.href=URL.createObjectURL(new Blob([draft.value],{type:'text/plain;charset=utf-8'}));
 link.download=r.name+'-ocr.txt';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
window.addEventListener('resize',resize);select(0);
</script></html>"""


def export(folders, output):
    data = json.dumps([take(p) for p in folders], separators=(',',':'), allow_nan=False)
    output.write_text(PAGE.replace('TAKES', data.replace('<', r'\u003c')), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    export(args.folders, args.out)
