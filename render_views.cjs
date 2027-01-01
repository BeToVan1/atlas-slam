// Render saved camera poses with the same CPU rasterizer as the offline viewer.
// The temporary input is typed mesh data. No page scripts or photos are loaded.
const fs = require('node:fs');
const path = require('node:path');
const {cameraRasterizer, attachSampler} = require('./camera_view.js');

const root = process.argv[2];
const file = name => path.join(root, name);
const camera = JSON.parse(fs.readFileSync(file('camera.json'), 'utf8'));
function array(name, Type) {
  const buf = fs.readFileSync(file(name));
  return new Type(buf.buffer, buf.byteOffset, buf.length / Type.BYTES_PER_ELEMENT);
}
const texture = {
  uv: array('uv', Uint16Array), pixels: array('atlas', Uint8Array),
  width: camera.atlasWidth
};
attachSampler(texture);
const render = cameraRasterizer(camera, array('xyz', Float32Array),
  array('normals', Float32Array), array('faces', Uint32Array),
  array('colors', Uint8Array), texture);
for (const i of camera.indices) {
  for (const style of camera.styles) {
    texture.enabled = style === 'photos';
    const {color, depth} = render(camera.poses[i]);
    // Holes have zero inverse depth. Never score stale RGB in those pixels.
    fs.writeFileSync(file(i + '.' + style), color);
    if (style === camera.styles[0]) fs.writeFileSync(file(i + '.inv'), depth);
  }
}
