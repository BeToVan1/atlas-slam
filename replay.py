"""Create a standalone top-down replay from the actual ICP iterations."""
import json
import numpy as np
from scipy.spatial import cKDTree
from register import BUILD, experiment, place

ref, local, history, truth = experiment()
tree = cKDTree(ref)
frames = []
for x,z,yaw,rms,count in history:
    moved = place(local,[x,z,yaw])
    d, ids = tree.query(moved)
    sample = np.flatnonzero(d < .25)[::45]
    lines = np.column_stack((moved[sample][:,[0,2]],ref[ids[sample]][:,[0,2]]))
    frames.append([x,z,yaw,rms,count,lines.round(4).tolist()])
page = """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>ATLAS | Aligning two scans</title>
<style>
*{box-sizing:border-box}body{max-width:1040px;margin:auto;padding:2vw;background:#081421;color:#eaf2ff;font:16px system-ui}header,section,footer{display:flex;align-items:center;gap:14px;flex-wrap:wrap}header{margin:8px 0 18px}b{color:#60ebd4;letter-spacing:4px}section{background:#122638;padding:15px;border-radius:12px;justify-content:space-between}small,p{color:#acc4d7}strong{display:block;font:22px monospace}canvas{width:100%;display:block;max-height:57vh;object-fit:contain}button{border:0;border-radius:7px;padding:9px 16px;background:#62e2c7;font:inherit;cursor:pointer}input{accent-color:#62e2c7}input[type=range]{flex:1;min-width:110px}label{font-size:14px}p{font-size:14px;line-height:1.6}
</style>
<header><b>ATLAS</b> Scan alignment &nbsp; / &nbsp; top view <span style="color:#60ebd4">● Fixed</span><span style="color:#ffb066">● Moving</span><label><input type=checkbox id="links"> Show sample matches</label></header>
<section><small>Iteration<strong id="step"></strong></small><small>Position error<strong id="pos"></strong></small><small>Yaw error<strong id="yaw"></strong></small><small>Match RMS<strong id="rms"></strong></small><small>Accepted pairs<strong id="pairs"></strong></small></section>
<canvas width=1400 height=760 id="plot"></canvas>
<footer><button id="play">Play</button><input type=range id="time" min=0 value=0 aria-label="ICP iteration"><button id="end">Final</button><label><input type=checkbox id="zoom"> Zoom to back wall</label></footer>
<p>Each step revises the pose of the same second scan. The grid is 50 cm. Position and yaw errors use the known simulated pose. ICP sees only the scans and the initial guess. Match RMS measures 3D separation of accepted pairs.</p>
<script>
const [fixed,moving,frames,truth]=DATA;
const el=id=>document.getElementById(id), t=el('time'),g=el('plot').getContext('2d');
t.max=frames.length-1;
function draw(){
 const [x,z,a,r,n,lines]=frames[+t.value],c=Math.cos(a),s=Math.sin(a);
 const zoom=el('zoom').checked,k=zoom?490:173;
 const X=v=>700+k*(v+(zoom?1:0)),Z=v=>(zoom?240:700)-k*(v-(zoom?3.75:0));
 function line(x,z,u,v){g.beginPath();g.moveTo(X(x),Z(z));g.lineTo(X(u),Z(v));g.stroke()}
 g.clearRect(0,0,1400,760);g.strokeStyle='#1c3447';
 for(let i=-5;i<=5;i+=.5){line(i,-5,i,5);line(-5,i,5,i)}
 g.fillStyle='#60ebd4aa';for(const [u,v] of fixed)g.fillRect(X(u)-2,Z(v)-2,5,5);
 g.fillStyle='#ffab58aa';for(const [u,v] of moving)g.fillRect(X(x+c*u+s*v)-2,Z(z+c*v-s*u)-2,5,5);
 if(el('links').checked){g.strokeStyle='#fff';for(const pair of lines)line(...pair)}
 for(const [u,v,h,color] of [[0,0,0,'#60ebd4'],[x,z,a,'#ffab58']]){
 g.strokeStyle=color;g.lineWidth=4;line(u,v,u+.22*Math.sin(h),v+.22*Math.cos(h));g.lineWidth=1;g.fillStyle=color;g.beginPath();g.arc(X(u),Z(v),8,0,7);g.fill()}
 el('step').textContent=t.value+' / '+t.max;
 el('pos').textContent=(100*Math.hypot(x-truth[0],z-truth[1])).toFixed(2)+' cm';
 el('yaw').textContent=(180*Math.abs(a-truth[2])/Math.PI).toFixed(2)+'°';
 el('rms').textContent=(100*r).toFixed(2)+' cm';el('pairs').textContent=n;
}
let timer;
function stop(){clearInterval(timer);timer=null;el('play').textContent='Play'}
el('play').onclick=()=>{if(timer)return stop();if(+t.value===+t.max)t.value=0;draw();el('play').textContent='Pause';timer=setInterval(()=>{t.stepUp();draw();if(+t.value===+t.max)stop()},140)};
el('end').onclick=()=>{stop();t.value=t.max;draw()};t.oninput=()=>{stop();draw()};el('links').onchange=el('zoom').onchange=draw;draw();
</script></html>"""
data = [p[:,[0,2]].round(5).tolist() for p in (ref,local)] + [frames,truth.tolist()]
(BUILD/'Registration.html').write_text(page.replace('DATA',json.dumps(data)),encoding='utf8')
