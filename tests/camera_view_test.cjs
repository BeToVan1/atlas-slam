// Run with node --test tests/camera_view_test.cjs. No browser or scan needed.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '..', 'camera_view.js'), 'utf8');

test('offline scoring reads inverse depth and clears it between poses', () => {
  const {cameraRasterizer} = require('../camera_view.js');
  const render = cameraRasterizer({width:16, height:16, lens:[6,6,8,8]},
    [-2,-2,-2, 2,-2,-2, 0,2,-2], [0,0,1, 0,0,1, 0,0,1],
    [0,1,2], [255,0,0, 255,0,0, 255,0,0]);
  const center = 8*16 + 8;
  const frame = render([1,0,0,0, 0,1,0,0, 0,0,1,0]);
  assert.equal(frame.depth[center], .5);
  assert.equal(frame.color[center*3], 255);
  const behind = render([1,0,0,0, 0,1,0,0, 0,0,1,3]);
  assert.equal(behind.depth[center], 0);
});

test('only closer neighbors darken a pixel', () => {
  const viewer = {};
  vm.runInNewContext(source, viewer);
  const sample = [{dx: 1, dy: 0, scale: 10}];
  const light = (next) => viewer.reliefLight([1, next], 2, 1, 0, 0, sample);
  assert.equal(light(0), 1);
  assert.equal(light(.5), 1);
  assert.equal(light(1), 1);
  assert.ok(light(2) < 1);
  // No wrapping from the last column to the next row.
  assert.equal(viewer.reliefLight([1, 2], 1, 2, 0, 0, sample), 1);
});

test('relief changes color, keeps holes transparent and toggles back exactly', () => {
  const controls = {};
  const byId = id => controls[id] ??= {setAttribute(name, value) { this[name] = value; }};
  let pixels;
  byId('perspective').getContext = () => ({
    createImageData: (w,h) => ({data: new Uint8ClampedArray(w*h*4)}),
    putImageData: image => { pixels = image.data.slice(); }
  });
  const viewer = {byId, canvas: {}, document: {querySelector: () => ({})}};
  vm.runInNewContext(source, viewer);
  const pose = [1,0,0,0, 0,1,0,0, 0,0,1,0];
  const camera = {width: 16, height: 16, lens: [6,6,8,8], poses: [pose], pivot: true};
  viewer.setupCamera(camera, [-1,-1,-1, 1,-1,-1, 0,1,-1],
                     [0,0,1, 0,0,1, 0,0,1], [0,1,2], () => {});
  const original = pixels;
  assert.equal(original[3], 0);
  assert.equal(original[4*(8*16+8)+3], 255);
  controls.relief.onclick();
  assert.notDeepEqual(pixels, original);
  for (let i=3; i<pixels.length; i+=4) assert.equal(pixels[i], original[i]);
  controls.relief.onclick();
  assert.deepEqual(pixels, original);
});

test('camera view interpolates vertex colors by depth and leaves gaps transparent', () => {
  const controls = {};
  const byId = id => controls[id] ??= {
    setAttribute(name, value) { this[name] = value; },
    getAttribute(name) { return this[name]; }
  };
  let pixels;
  byId('perspective').getContext = () => ({
    createImageData: (w,h) => ({data: new Uint8ClampedArray(w*h*4)}),
    putImageData: image => { pixels = image.data.slice(); }
  });
  const viewer = {byId, canvas: {}, document: {querySelector: () => ({})}};
  vm.runInNewContext(source, viewer);
  const pose = [1,0,0,0, 0,1,0,0, 0,0,1,0];
  const camera = {width:16, height:16, lens:[6,6,8,8], poses:[pose], pivot:false};
  // The center has screen weights 1/4, 1/4, 1/2. Blue is twice as far away.
  viewer.setupCamera(camera, [-1,-1,-1, 1,-1,-1, 0,2,-2],
                     [0,0,1, 0,0,1, 0,0,1], [0,1,2], () => {},
                     [255,0,0, 0,255,0, 0,0,255]);
  const center = 4*(8*16+8);
  assert.deepEqual(Array.from(pixels.slice(center,center+4)), [85,85,85,255]);
  assert.equal(pixels[3], 0);
  const original = pixels;
  controls.relief.onclick();
  assert.notDeepEqual(pixels, original);
  controls.relief.onclick();
  assert.deepEqual(pixels, original);
  controls.solid.onclick();
  assert.equal(controls.rgb.hidden, false);
});
