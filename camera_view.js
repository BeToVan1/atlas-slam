// Sample a spiral around each pixel to bring out changes in depth.
// The buffer holds 1/Z, so a larger value means a closer surface.
function reliefSamples(width) {
  const samples = [];
  for (let i=0; i<36; ++i) {
    const angle = i*2.4; // Approximately the golden angle in radians.
    const radius = Math.max(1, width/640 * 2 * Math.pow(17, i/35));
    samples.push({dx: Math.round(radius*Math.cos(angle)),
                  dy: Math.round(radius*Math.sin(angle)), scale: width*.35/radius});
  }
  return samples;
}

function reliefLight(depth, w, h, x, y, samples) {
  const center = depth[y*w+x];
  let shadow = 0;
  for (const sample of samples) {
    const u = x+sample.dx, v = y+sample.dy;
    if (u<0 || u>=w || v<0 || v>=h) continue;
    const neighbor = depth[v*w+u];
    if (neighbor <= center) continue; // Includes holes (zero).
    const change = (neighbor/center - 1) * sample.scale;
    // Ignore small variations and cap each contribution at one.
    shadow += Math.min(1, Math.max(0, change-.18));
  }
  return Math.exp(-2.2*shadow/samples.length);
}

// Share the same photo interpolation and triangle projection with offline scoring.
function attachSampler(texture) {
  texture.sample=(dst,offset,a,b,c,u,v,r)=>{
   const {uv,pixels,width}=texture;
   a*=2;b*=2;c*=2;
   if(!texture.enabled||!uv[a])return false;
   const x=(u*uv[a]+v*uv[b]+r*uv[c])/16;
   const y=(u*uv[a+1]+v*uv[b+1]+r*uv[c+1])/16;
   const i=Math.floor(x),j=Math.floor(y),dx=x-i,dy=y-j;
   const top=3*(j*width+i),bottom=top+3*width;
   for(let k=0;k<3;k++){
    const first=(1-dx)*pixels[top+k]+dx*pixels[top+3+k];
    const last=(1-dx)*pixels[bottom+k]+dx*pixels[bottom+3+k];
    dst[offset+k]=(1-dy)*first+dy*last;
   }
   return true;
  };
}

function cameraRasterizer(path, world, normals, faces, rgb, texture=null) {
  const {width:w,height:h} = path;
  const [fx,fy,cx,cy] = path.lens;
  const screen = new Float32Array(world.length);
  const light = new Float32Array(world.length/3);
  const depth = new Float32Array(w*h);
  const brightness = new Float32Array(w*h);
  const color = rgb?.length ? new Uint8ClampedArray(w*h*3) : null;
  // Buffers are reused. Zero inverse depth marks a hole, regardless of color.
  return function render(m) {
    depth.fill(0);
    for (let i=0; i<world.length; i+=3) {
      // OBJ forward is -Z. Convert to ATLAS and apply R transpose * (point - t).
      const x=world[i]-m[3], y=world[i+1]-m[7], z=-world[i+2]-m[11];
      const forward=m[2]*x+m[6]*y+m[10]*z;
      screen[i+2]=0;
      if (forward<.05) continue;
      screen[i]=cx+fx*(m[0]*x+m[4]*y+m[8]*z)/forward;
      screen[i+1]=cy-fy*(m[1]*x+m[5]*y+m[9]*z)/forward;
      screen[i+2]=1/forward;
      const nx=normals[i], ny=normals[i+1], nz=-normals[i+2];
      const facing=nx*m[2]+ny*m[6]+nz*m[10];
      const side=nx*m[0]+ny*m[4]+nz*m[8];
      light[i/3]=.49+.51*Math.max(0,Math.sign(-facing)*(.61*ny-.34*side-.71*facing));
    }
    for (let i=0; i<faces.length; i+=3) {
      const a=3*faces[i], b=3*faces[i+1], c=3*faces[i+2];
      if (!screen[a+2] || !screen[b+2] || !screen[c+2]) continue;
      const x0=screen[a], y0=screen[a+1], x1=screen[b], y1=screen[b+1], x2=screen[c], y2=screen[c+1];
      const det=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2);
      if (Math.abs(det)<1e-7) continue;
      const left=Math.max(0,Math.ceil(Math.min(x0,x1,x2))), right=Math.min(w-1,Math.max(x0,x1,x2));
      const top=Math.max(0,Math.ceil(Math.min(y0,y1,y2))), bottom=Math.min(h-1,Math.max(y0,y1,y2));
      for (let y=top; y<=bottom; ++y) for (let x=left; x<=right; ++x) {
        const u=((y1-y2)*(x-x2)+(x2-x1)*(y-y2))/det;
        const v=((y2-y0)*(x-x2)+(x0-x2)*(y-y2))/det, r=1-u-v;
        if (u<0 || v<0 || r<0) continue;
        // Reciprocal depth interpolates linearly in screen space. Closest wins.
        const A=u*screen[a+2], B=v*screen[b+2], C=r*screen[c+2];
        const inv=A+B+C, slot=y*w+x;
        if (inv<=depth[slot]) continue;
        depth[slot]=inv;
        brightness[slot]=(A*light[a/3]+B*light[b/3]+C*light[c/3])/inv;
        if (color && !texture?.sample(color,3*slot,faces[i],faces[i+1],faces[i+2],A/inv,B/inv,C/inv)) {
          // Use the same perspective-correct weights as the visible triangle.
          for (let channel=0; channel<3; ++channel)
            color[3*slot+channel]=(A*rgb[a+channel]+B*rgb[b+channel]+C*rgb[c+channel])/inv;
        }
      }
    }
    return {depth, brightness, color};
  };
}

if (typeof module !== 'undefined') module.exports = {cameraRasterizer, attachSampler};

// Project the saved triangles from a recorded pose. The viewer contains no
// depth frames, so any holes in the mesh remain visible along the path.
function setupCamera(path, world, normals, faces, orbitMode, rgb, texture=null) {
  const view = byId('perspective'), slider = byId('position');
  const ctx = view.getContext('2d');
  const w = view.width = path.width, h = view.height = path.height;
  const render = cameraRasterizer(path, world, normals, faces, rgb, texture);
  let depth, brightness, color;
  const relief = byId('relief'), samples = reliefSamples(w);
  let useRelief = false;
  const image = ctx.createImageData(w,h);
  const button = byId('camera'), hint = byId('hint'), legend = byId('legend');
  const orbitHint = hint.textContent, orbitLegend = legend.textContent;
  slider.max = path.poses.length;
  slider.value = Math.ceil(path.poses.length/2);

  function renderPose() {
    const m = path.poses[Number(slider.value)-1];
    let scan = '';
    if (path.starts) {
      // The slider starts at 1, but the array of camera poses starts at 0.
      const index = path.starts.findLastIndex(start => start <= Number(slider.value) - 1);
      scan = (index < 26 ? String.fromCharCode(65 + index) : 'Scan ' + (index + 1)) + '  ';
    }
    byId('frame').textContent = scan+slider.value+' / '+path.poses.length;
    ({depth, brightness, color} = render(m));
    paintCamera();
  }

  // A style change reuses the visible surfaces at the current pose.
  function paintCamera() {
    image.data.fill(0);
    for (let y=0; y<h; ++y) for (let x=0; x<w; ++x) {
      const slot=y*w+x, inv=depth[slot];
      if (!inv) continue;
      const value=brightness[slot], k=slot*4;
      if (useRelief) {
        const tone=(64+186*value)*reliefLight(depth,w,h,x,y,samples);
        image.data[k]=tone;
        image.data[k+1]=tone*.99;
        image.data[k+2]=tone*.96;
      } else if (color) {
        image.data[k]=color[3*slot];
        image.data[k+1]=color[3*slot+1];
        image.data[k+2]=color[3*slot+2];
      } else {
        const far=Math.min(1, Math.max(0,(1/inv-.6)/2.4));
        image.data[k]=value*(122-58*far);
        image.data[k+1]=value*(250-120*far);
        image.data[k+2]=value*(217+25*far);
      }
      image.data[k+3]=255;
    }
    if (texture) byId('detail').setAttribute('aria-pressed',String(texture.enabled&&!useRelief));
    legend.textContent=useRelief ? 'Relief shading · Dark gaps indicate missing surfaces' :
        texture?.enabled ? 'Photo texture · Gaps indicate missing surfaces' :
        color ? 'Fused camera color · Gaps indicate missing surfaces' : 'Near · mint     /     Far · blue';
    ctx.putImageData(image,0,0);
  }

  function select(camera,points=false) {
    canvas.hidden=camera;
    document.querySelector('aside').hidden=camera;
    view.hidden=byId('scrub').hidden=!camera;
    byId('inside').hidden=byId('reset').hidden=camera;
    button.setAttribute('aria-pressed',String(camera));
    hint.textContent=camera ? 'Move the slider to follow the scan or select Surface to orbit' : orbitHint;
    if (color) byId('rgb').hidden=camera;
    legend.textContent=color && byId('rgb').getAttribute('aria-pressed')==='false'
        ? 'Color indicates height' : orbitLegend;
    if (camera) {
      if (texture) byId('detail').disabled=false;
      for (const id of ['solid','points']) byId(id).setAttribute('aria-pressed','false');
      renderPose();
    } else orbitMode(points);
  }

  if (texture) texture.refresh=()=>{
    useRelief=false;
    relief.setAttribute('aria-pressed','false');
    renderPose();
  };
  button.hidden=false;
  relief.onclick=()=>{
    useRelief=!useRelief;
    relief.setAttribute('aria-pressed',String(useRelief));
    paintCamera();
  };
  button.onclick=()=>select(true);
  byId('solid').onclick=()=>select(false);
  byId('points').onclick=()=>select(false,true);
  slider.oninput=renderPose;
  select(Boolean(rgb?.length) || path.pivot);
}
