"""Turn the OBJ written by atlas_surface into an offline, interactive WebGL viewer."""
import argparse
import base64
import json
import struct
from pathlib import Path

import numpy as np


def read_obj(path, *, with_colors=False):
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
    if with_colors:
        if xyz.shape != (len(vertices), 6):
            raise ValueError("Expected an RGB triplet after every vertex")
        xyz, colors = xyz[:, :3], xyz[:, 3:]
        if not np.isfinite(colors).all() or np.any((colors < 0) | (colors > 1)):
            raise ValueError("Invalid vertex colors")
    n = np.asarray(normals, dtype="<f4")
    triangles = np.asarray(faces, dtype=np.int64)
    if (xyz.shape != (len(vertices), 3) or n.shape != xyz.shape or
            triangles.shape != (len(faces), 3) or not len(faces) or
            not np.isfinite(xyz).all() or not np.isfinite(n).all() or
            triangles.min() < 0 or triangles.max() >= len(vertices)):
        raise ValueError("Expected an ATLAS OBJ with triangular faces and vertex normals")
    mesh = xyz, n, triangles.astype("<u4")
    if with_colors:
        return mesh, np.rint(colors * 255).astype(np.uint8)
    return mesh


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


def registered_colors(xyz, rgb, reference):
    """Sample an RGB image already aligned to the first depth frame's pixel grid."""
    from PIL import Image

    with reference.open("rb") as stream:
        if stream.read(9) != b"ATLAS01\0F":
            raise ValueError("Expected the original ATLAS depth clip")
        header = stream.read(48)
        if len(header) != 48:
            raise ValueError("Incomplete reference frame header")
        _, width, height, fx, fy, cx, cy = struct.unpack("<Qii4d", header)
    if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
        raise ValueError("Invalid reference calibration")

    # atlas_surface writes OBJ coordinates with Y up and the camera looking down -Z.
    depth = -xyz[:, 2]
    if np.any(depth <= 0):
        raise ValueError("Expected vertices in front of the reference camera")
    col = np.rint(cx + fx * xyz[:, 0] / depth)
    row = np.rint(cy - fy * xyz[:, 1] / depth)
    if not ((col >= 0) & (col < width) & (row >= 0) & (row < height)).all():
        raise ValueError("Mesh projects outside the reference image")
    with Image.open(rgb) as image:
        if image.size != (width, height):
            raise ValueError("RGB must match the full reference frame size")
        return np.asarray(image.convert("RGB"))[row.astype(int), col.astype(int)]


def export(source, output, *, room=False, simulated=False, scan=None, pivot=False, additional=None,
           rgb=None, reference=None):
    if output.suffix.lower() != ".html":
        raise ValueError("Use an .html destination")
    if (rgb is None) != (reference is None):
        raise ValueError("Provide both --rgb and --reference")
    if rgb is not None and (room or scan or additional):
        raise ValueError("Registered color requires a single camera-local surface")
    mesh = read_obj(source)
    colors = registered_colors(mesh[0], rgb, reference) if rgb is not None else None
    write_viewer(mesh, output, colors=colors, room=room, simulated=simulated,
                 scan=scan, pivot=pivot, additional=additional)


def write_viewer(mesh, output, *, colors=None, first_counts=None, view_count=2, room=False, simulated=False,
                 scan=None, pivot=False, additional=None, texture=None, scan_starts=None):
    if output.suffix.lower() != ".html":
        raise ValueError("Use an .html destination")
    page = Path(__file__).with_name("surface_template.html").read_text(encoding="utf-8")
    if first_counts:
        page = page.replace("Surface inspector", "Multi-view preview")
        if view_count == 3:
            page = page.replace("Second view", "Third view")
    page = page.replace("@FIRST_COUNTS@", json.dumps(first_counts))
    page = page.replace("@ROOM@", "true" if room else "false")
    path = camera_path(scan, pivot, additional) if scan else None
    if scan_starts is not None:
        path["starts"] = scan_starts
    page = page.replace("@PATH@", json.dumps(path, allow_nan=False, separators=(",", ":")))
    script = ""
    if scan or texture is not None:
        script = Path(__file__).with_name("camera_view.js").read_text(encoding="utf-8")
    page = page.replace("@CAMERA_VIEW@", script)
    if room:
        label = "SIMULATED ROOM" if simulated else "ROOM SCAN"
        page = page.replace("Surface inspector", "Room inspector").replace("FIXED VIEWPOINT", label)
    if colors is not None:
        if colors.dtype != np.uint8 or colors.shape != mesh[0].shape:
            raise ValueError("Expected one RGB triplet per vertex")
        label = "THREE VIEWS" if view_count == 3 else "TWO VIEWS"
        page = page.replace("FIXED VIEWPOINT", label if first_counts else "REGISTERED RGB-D")
    payload = b"" if colors is None else colors.tobytes()
    page = page.replace("@RGB@", base64.b64encode(payload).decode("ascii"))
    texture_data = None
    if texture is not None:
        uv, atlas = texture
        if colors is None or uv.shape != (len(mesh[0]), 2) or uv.dtype != "<u2":
            raise ValueError("Texture needs vertex colors and one uint16 UV pair per vertex")
        if atlas.ndim != 3 or atlas.shape[2] != 3 or atlas.dtype != np.uint8:
            raise ValueError("Expected an RGB texture atlas")
        height, width = atlas.shape[:2]
        if not (0 < width <= 4096 and 0 < height <= 4096) or np.any(uv / 16 > [width-1, height-1]):
            raise ValueError("Invalid texture dimensions or UV coordinates")
        texture_data = dict(width=width, height=height,
                            uv=base64.b64encode(uv.tobytes()).decode("ascii"),
                            pixels=base64.b64encode(atlas.tobytes()).decode("ascii"))
    page = page.replace("@TEXTURE@", json.dumps(texture_data))
    for key, data in zip(("VERTICES", "NORMALS", "TRIANGLES"), mesh):
        page = page.replace("@" + key + "@", base64.b64encode(data.tobytes()).decode("ascii"))
    with output.open("x", encoding="utf-8") as out:
        out.write(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rgb", type=Path, help="Color image registered to the first depth frame")
    parser.add_argument("--reference", type=Path, help="Original .atlas depth clip for --rgb")
    args = parser.parse_args()
    export(args.source, args.output, rgb=args.rgb, reference=args.reference)
