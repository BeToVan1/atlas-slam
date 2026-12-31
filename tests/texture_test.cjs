const test = require('node:test');
const assert = require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');

test('photo detail follows a triangle in both camera and orbit views', () => {
  const html=fs.readFileSync(path.join(__dirname,'..','surface_template.html'),'utf8');
  const controls={};
  const button=id=>controls[id]??={setAttribute(k,v){this[k]=String(v)},getAttribute(k){return this[k]}};
  function canvas(){
    const target={width:32,height:32,clientWidth:32,clientHeight:32};
    target.getContext=name=>name==='2d'?{
      createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),
      putImageData:img=>{target.pixels=img.data.slice()}
    }:null;
    return target;
  }
  const orbit=canvas(), camera=canvas();
  controls.perspective=camera;
  const document={querySelector:q=>q==='aside'?{}:orbit,getElementById:button};
  const encode=a=>Buffer.from(a.buffer).toString('base64');
  const data={
    CAMERA_VIEW:fs.readFileSync(path.join(__dirname,'..','camera_view.js'),'utf8'),
    VERTICES:encode(new Float32Array([-1,-1,-1, 1,-1,-1, 0,1,-1])),
    NORMALS:encode(new Float32Array([0,0,1,0,0,1,0,0,1])),
    TRIANGLES:encode(new Uint32Array([0,1,2])),
    RGB:encode(new Uint8Array([255,0,0,255,0,0,255,0,0])),
    TEXTURE:JSON.stringify({width:8,height:8,uv:encode(new Uint16Array([16,96,96,96,56,16])),
      pixels:encode(new Uint8Array(Array(64).fill([0,255,0]).flat()))}),
    PATH:JSON.stringify({width:16,height:16,lens:[6,6,8,8],poses:[[1,0,0,0,0,1,0,0,0,0,1,0]]}),
    ROOM:'false',FIRST_COUNTS:'null'
  };
  const js=html.split('<script>')[1].split('</script>')[0].replace(/@([A-Z_]+)@/g,(_,key)=>data[key]);
  vm.runInNewContext(js,{document,atob,devicePixelRatio:1,ResizeObserver:class{observe(){}}});
  assert.ok(!button('err').textContent,button('err').textContent);
  const pixel=(view,w)=>Array.from(view.pixels.slice(4*(w+1)*w/2,4*(w+1)*w/2+4));
  assert.deepEqual(pixel(camera,16),[0,255,0,255]);
  const textured=camera.pixels;
  button('detail').onclick();
  assert.deepEqual(pixel(camera,16),[255,0,0,255]);
  for(let i=3;i<textured.length;i+=4)assert.equal(camera.pixels[i],textured[i]);
  button('solid').onclick();
  assert.deepEqual(pixel(orbit,32),[255,0,0,255]);
  button('detail').onclick();
  assert.deepEqual(pixel(orbit,32),[0,255,0,255]);
  button('camera').onclick();
  assert.deepEqual(camera.pixels,textured);
});
