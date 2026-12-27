"""Turn the OBJ written by atlas_surface into an offline, interactive WebGL viewer."""
import argparse
import base64
from pathlib import Path

import numpy as np


def read_obj(path):
    vertices, normals, faces = [], [], []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "v":
                vertices.append(fields[1:])
            elif fields[0] == "vn":
                normals.append(fields[1:])
            elif fields[0] == "f":
                faces.append([int(v.split("/")[0]) - 1 for v in fields[1:]])
    xyz = np.asarray(vertices, dtype="<f4")
    n = np.asarray(normals, dtype="<f4")
    triangles = np.asarray(faces, dtype=np.int64)
    if (xyz.shape != (len(vertices), 3) or n.shape != xyz.shape or
            triangles.shape != (len(faces), 3) or not len(faces) or
            not np.isfinite(xyz).all() or not np.isfinite(n).all() or
            triangles.min() < 0 or triangles.max() >= len(vertices)):
        raise ValueError("Expected an ATLAS OBJ with triangular faces and vertex normals")
    return xyz, n, triangles.astype("<u4")


def export(source, output, *, room=False, simulated=False):
    if output.suffix.lower() != ".html":
        raise ValueError("Use an .html destination")
    page = Path(__file__).with_name("surface_template.html").read_text(encoding="utf-8")
    page = page.replace("@ROOM@", "true" if room else "false")
    if room:
        label = "SIMULATED ROOM" if simulated else "ROOM SCAN"
        page = page.replace("Surface inspector", "Room inspector").replace("FIXED VIEWPOINT", label)
    for key, data in zip(("VERTICES", "NORMALS", "TRIANGLES"), read_obj(source)):
        page = page.replace("@" + key + "@", base64.b64encode(data.tobytes()).decode("ascii"))
    with output.open("x", encoding="utf-8") as out:
        out.write(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)
