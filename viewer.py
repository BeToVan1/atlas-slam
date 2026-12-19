"""Run from the repository root after CTest to build a self-contained viewer."""
import json
from pathlib import Path

build = Path("build")
poses = [[float(v) for v in line.split(",")] for line in (build/"poses.csv").read_text().splitlines()]
lines = (build/"room.ply").read_text().splitlines()
points = [[round(float(v)*1000) for v in line.split()] for line in lines[lines.index("end_header")+1:]]
assert len(points) == len(poses)*3072
page = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ATLAS | Room survey</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#09131e;color:#e4f2fa;font:15px system-ui;display:flex;flex-direction:column;height:100dvh}
header,footer{padding:18px 4vw;background:#101e2c}header,.bar{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
strong{letter-spacing:4px;color:#6de5cc}small,output{color:#a9bfd1;font:13px monospace}button{background:#203547;color:#e4f2fa;border:1px solid #395366;border-radius:7px;padding:9px 14px;font:inherit;cursor:pointer}button:hover{border-color:#79ead1}button[aria-pressed=true],#play{background:#73e4cb;color:#092027}main{position:relative;flex:1;min-height:260px}canvas{position:absolute;width:100%;height:100%;touch-action:none;cursor:grab}input{flex:1;min-width:100px;accent-color:#73e4cb}aside{position:absolute;left:4vw;top:16px;pointer-events:none;color:#abc0ce;line-height:1.8;font-size:13px}footer small{display:block;margin-top:12px}b{color:#ffb566}i{color:#72e6ff;font-style:normal}
</style>
<header><strong>ATLAS</strong> Room survey <small style="margin-right:auto">06 × 05 m</small><button id="mode" aria-pressed="false">Current scan only</button><button id="topview">Top view</button><button id="reset">Reset view</button></header>
<main><canvas id="plot"></canvas><aside><output id="stats"></output><br><b>◆ Camera & path</b> &nbsp; <i>● Latest scan</i></aside></main>
<footer><div class="bar"><button id="play">Play</button><input type="range" min="1" max="36" value="1" aria-label="Frame" id="time"><output id="counter"></output></div><small>Drag to orbit · Scroll to zoom · Scrub to review a frame · Walls are translucent to reveal the furniture</small></footer>
<script>
const poses=POSES_DATA,points=POINT_DATA,ctx=plot.getContext('2d');
let angle=-.52,tilt=.68,zoom=1,solo=false,timer=null,drag=null;
function render(){
 const w=plot.width=plot.clientWidth,h=plot.height=plot.clientHeight,n=+time.value;
 const s=Math.min(w/8.6,h/7.8)*zoom,a=Math.cos(angle),b=Math.sin(angle),c=Math.cos(tilt),d=Math.sin(tilt);
 function project(x,y,z){return [w/2+s*(a*x+b*z),h*.55-s*((a*z-b*x)*d+(y-1.15)*c)]}
 function line(p,q,color,width=1){ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();ctx.moveTo(...p);ctx.lineTo(...q);ctx.stroke()}
 for(let i=-3;i<=3;i++)line(project(i,0,-2.5),project(i,0,2.5),'#203041');
 for(let i=-2.5;i<=2.5;i++)line(project(-3,0,i),project(3,0,i),'#203041');
 const end=n*3072,start=solo?end-3072:0;
 for(let j=start;j<end;j++){
  const [x,y,z]=points[j],p=project(x/1000,y/1000,z/1000),latest=j>=end-3072;
  const shell=Math.abs(x)==3000||Math.abs(z)==2500||y==2800||y==0;
  ctx.fillStyle=latest?'#72e6ff':shell?'#6d91bb':'#7ce6b9';
  ctx.globalAlpha=shell?(latest?.45:.10):.85;
  const r=shell?1.6:2.4;ctx.fillRect(p[0],p[1],r,r)
 }
 ctx.globalAlpha=1;
 const camera=i=>project(...poses[i].slice(0,3));
 for(let j=1;j<n;j++)line(camera(j-1),camera(j),'#ffb566',2);
 const [x,y,z,yaw]=poses[n-1],p=camera(n-1);
 for(const offset of [-38.66,0,38.66]){
  const t=(yaw+offset)*Math.PI/180;line(p,project(x+.7*Math.sin(t),y,z+.7*Math.cos(t)),'#ffb566',offset?1:3)
 }
 ctx.fillStyle='#ffb566';ctx.beginPath();ctx.arc(...p,5,0,7);ctx.fill();
 stats.textContent=(end-start).toLocaleString()+' points • yaw '+Math.round(yaw)+'°';
 counter.textContent='Frame '+n+' / 36';
}
function pause(){clearInterval(timer);timer=null;play.textContent='Play'}
play.onclick=()=>{if(timer)return pause();if(+time.value===36)time.value=1;render();play.textContent='Pause';timer=setInterval(()=>{time.stepUp();render();if(+time.value===36)pause()},350)};
time.oninput=()=>{pause();render()};
mode.onclick=()=>{solo=!solo;mode.setAttribute('aria-pressed',solo);render()};
topview.onclick=()=>{angle=0;tilt=Math.PI/2;zoom=1;render()};
reset.onclick=()=>{angle=-.52;tilt=.68;zoom=1;render()};
plot.onpointerdown=e=>{drag=e;plot.setPointerCapture(e.pointerId)};
plot.onlostpointercapture=()=>drag=null;
plot.onpointermove=e=>{if(drag){angle+=(e.clientX-drag.clientX)*.009;tilt=Math.max(-1.57,Math.min(1.57,tilt+(e.clientY-drag.clientY)*.009));drag=e;render()}};
plot.onwheel=e=>{e.preventDefault();zoom=Math.min(4,Math.max(.5,zoom*Math.exp(-e.deltaY*.001)));render()};
window.onresize=render;render();
</script></html>"""
(build/"Room.html").write_text(page.replace("POSES_DATA",json.dumps(poses)).replace("POINT_DATA",json.dumps(points)),encoding="utf8")
