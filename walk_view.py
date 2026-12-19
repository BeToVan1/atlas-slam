"""Run after odometry.py. Render both estimates from saved local measurements."""
import json
import numpy as np
from register import BUILD
from odometry import place

d=np.load(BUILD/'walk.npz')
runs=[]
for path,pos,yaw in [('baseline','base_pos','base_yaw'),('path','pos','yaw')]:
    frames=[]
    for scan,pose in zip(d['scans'],d[path]):
        points=place(scan,pose)
        frames.append(np.rint(points[:,[0,2]]*1000).astype(int).tolist())
    runs.append([d[path].tolist(),d[pos].tolist(),d[yaw].tolist(),frames])
page="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>ATLAS / Odometry</title><style>
body{background:#08131e;color:#e3eff9;max-width:1130px;margin:auto;padding:2vw;font:16px system-ui}
header,footer,.row{display:flex;gap:14px;align-items:center;flex-wrap:wrap}header{margin-bottom:18px}b{color:#72edd2;letter-spacing:4px}h1{font-size:22px;font-weight:500;margin:0 auto 0 0}
button,select{background:#1b344a;border:1px solid #365169;color:white;padding:9px;border-radius:8px;font:inherit}
main{display:grid;grid-template-columns:1.6fr 1fr;gap:14px;margin-bottom:14px}section{background:#102233;border-radius:14px;padding:16px}
canvas{display:block;width:100%}svg{display:block;width:100%;margin-bottom:12px}small,p{font:14px/1.5 system-ui;color:#afc8df}output{font:22px monospace}
.row{justify-content:space-between}input{accent-color:#72edd2}input[type=range]{flex:1;min-width:140px}footer button{color:#08131e;background:#72edd2;min-width:90px}
@media(max-width:700px){main{grid-template-columns:1fr}}
</style>
<header><b>ATLAS</b><h1>Tracking a room walk</h1><select id="method" aria-label="Tracking method"><option>Point to point</option><option>Surface + motion fallback</option></select></header>
<main><section><div class=row><span style="color:#72edd2">━ Actual path</span><span style="color:#ffad62">┅ Estimated path</span><label><input type=checkbox checked id="map"> Show map</label></div>
<canvas id="scene" width=1200 height=940></canvas><small>Top view · 1 m grid · Arrows indicate camera heading</small></section>
<section><div class=row>Position error <output id="pos"></output></div><svg id="pg" viewBox="0 0 400 140"></svg>
<div class=row>Heading error <output id="yaw"></output></div><svg id="yg" viewBox="0 0 400 140"></svg>
<small>Charts show error relative to frame 1. Vertical scales adjust to each method. The white line marks the selected frame.</small></section></main>
<footer><button id="play">Replay</button><input id="frame" type=range min=1 max=36 value=36 aria-label="Frame"><span id="label"></span></footer>
<p id="note"></p><script>
const [truth,runs]=DATA, $=id=>document.getElementById(id), f=$('frame'),g=$('scene').getContext('2d');
function chart(id,data,k,unit){
 const peak=Math.max(...data),y=v=>120-90*v/peak,x=i=>12+i*10.6;
 $(id).innerHTML='<text x="10" y="18" fill="#acc7dc" font-size="14">Peak '+peak.toFixed(2)+unit+'</text><path stroke="#385168" d="M12 120H383"/><polyline fill="none" stroke="#ffad62" stroke-width="3" points="'+data.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/><path stroke="white" d="M'+x(k)+' 25V125"/><circle r="5" fill="white" cx="'+x(k)+'" cy="'+y(data[k])+'"/>';
}
function draw(){
 const m=$('method').selectedIndex,[path,err,angle,cloud]=runs[m],k=+f.value-1;
 const X=x=>600+123*x,Z=z=>600-123*z;
 g.clearRect(0,0,1200,940);g.fillStyle='#1b344a';
 for(let i=-5;i<=5;i++){g.fillRect(X(i),0,2,940);g.fillRect(0,Z(i),1200,2)}
 if($('map').checked)for(let i=0;i<=k;i++){
 g.fillStyle=i===k?'#7fd5ff66':'#58a4ff25';for(const [x,z] of cloud[i])g.fillRect(X(x/1000),Z(z/1000),4,4)}
 function trace(p,color,dash){
 g.strokeStyle=color;g.lineWidth=6;g.setLineDash(dash);g.beginPath();
 for(let i=0;i<=k;i++)g.lineTo(X(p[i][0]),Z(p[i][1]));g.stroke();g.setLineDash([]);
 const [x,z,h]=p[k];g.save();g.translate(X(x),Z(z));g.rotate(h);g.beginPath();g.moveTo(-14,8);g.lineTo(0,-30);g.lineTo(14,8);g.stroke();g.restore()}
 trace(truth,'#72edd2',[]);trace(path,'#ffad62',[11,9]);
 $('pos').textContent=(100*err[k]).toFixed(2)+' cm';$('yaw').textContent=angle[k].toFixed(2)+'°';
 chart('pg',err.map(v=>100*v),k,' cm');chart('yg',angle,k,'°');
 $('label').textContent='Frame '+(k+1)+' / 36';
 $('note').textContent=m?'The paths nearly coincide. When a surface gives too little information, the estimate uses the previous motion along the uncertain direction.':'Each scan is matched to the one before it. Earlier heading errors change the direction of later steps. Switch methods to compare the same frame.';
}
let timer;function stop(){clearInterval(timer);timer=null;$('play').textContent='Replay'}
$('play').onclick=()=>{if(timer)return stop();if(+f.value===36)f.value=1;draw();$('play').textContent='Pause';timer=setInterval(()=>{f.stepUp();draw();if(+f.value===36)stop()},340)};
f.oninput=()=>{stop();draw()};$('map').onchange=$('method').onchange=draw;draw();
</script></html>"""
(BUILD/'Odometry.html').write_text(page.replace('DATA',json.dumps([d['truth'].tolist(),runs])),encoding='utf8')
