"""Run after ctest from the repository root. No third-party dependencies."""
from pathlib import Path
import base64
import csv
import json
import struct

build = Path('build')
with (build/'poses.csv').open() as f:
    poses = [list(map(float, row)) for row in csv.reader(f)]
with (build/'depth.csv').open() as f:
    data = b''.join(struct.pack('<dd', float(d), float(n)) for d,n in csv.reader(f))
assert len(data) == 16 * 3072 * len(poses)
html = Path('drift.html').read_text(encoding='utf8')
html = html.replace('POSE_DATA', json.dumps(poses)).replace('SAMPLES', base64.b64encode(data).decode())
(build/'Drift.html').write_text(html, encoding='utf8')
