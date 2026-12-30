"""Turn the OBJ written by atlas_surface into an offline, interactive WebGL viewer."""
import argparse
import base64
import json
import struct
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


def camera_path(scan, pivot=False, additional=None):
    """Read just the lens and poses, skipping the raw depth payloads."""
    with scan.open("rb") as stream:
        header = stream.read(44)
        if len(header) != 44:
            raise ValueError("Incomplete room header")
        magic, width, height, *lens = struct.unpack("<4sii4d", header)
        if (magic not in (b"ATR1", b"ATS1") or not 3 <= width <= 4096 or
                not 3 <= height <= 4096 or not np.isfinite(lens).all() or min(lens[:2]) <= 0):
            raise ValueError("Invalid room calibration")
        count, extra = divmod(scan.stat().st_size - 44, 104 + 2*width*height)
        if extra or not count:
            raise ValueError("Incomplete room views")
        poses = []
        for _ in range(count):
            _, *values = struct.unpack("<Q12d", stream.read(104))
            if pivot:
                values[3] = values[7] = values[11] = 0.
            poses.append(values)
            stream.seek(2*width*height, 1)
    path = dict(width=width, height=height, lens=lens, poses=poses, pivot=pivot)
    if additional:
        # Accept the original single pair as well as repeated --add-scan pairs.
        if isinstance(additional[0], Path):
            additional = [additional]
        path["split"] = len(poses)
        path["starts"] = [0]
    for moving, matrix_file in additional or []:
        other = camera_path(moving, pivot)
        if any(path[key] != other[key] for key in ("width", "height", "lens")):
            raise ValueError("Camera paths must have the same calibration")
        # Use the same moving-to-reference transform as TSDF fusion.
        transform = np.loadtxt(matrix_file).reshape(4, 4)
        path["starts"].append(len(poses))
        for values in other["poses"]:
            local = np.eye(4)
            local[:3] = np.asarray(values).reshape(3, 4)
            poses.append((transform @ local)[:3].ravel().tolist())
    return path


def export(source, output, *, room=False, simulated=False, scan=None, pivot=False, additional=None):
    if output.suffix.lower() != ".html":
        raise ValueError("Use an .html destination")
    page = Path(__file__).with_name("surface_template.html").read_text(encoding="utf-8")
    page = page.replace("@ROOM@", "true" if room else "false")
    path = camera_path(scan, pivot, additional) if scan else None
    page = page.replace("@PATH@", json.dumps(path, allow_nan=False, separators=(",", ":")))
    script = Path(__file__).with_name("camera_view.js").read_text(encoding="utf-8") if scan else ""
    page = page.replace("@CAMERA_VIEW@", script)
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
