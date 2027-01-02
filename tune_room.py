"""Tune fusion on aligned RGB-D scans, keeping selection and check views separate."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

from depth_completion import complete_scan
from depth_consistency import RULES, compare_sweeps
from multi_scan import read_scan
from plane_completion import complete_planes
from room_scan import BIN
from room_texture import texture_mesh
from surface_view import camera_path, read_obj, write_viewer


def partition(starts, count):
    """Interleave two holdouts in each sweep. Positions are fixed before tuning."""
    groups = {"build": [], "select": [], "check": []}
    if not starts or starts[0] != 0:
        raise ValueError("Expected the first scan to start at zero")
    for start, stop in zip(starts, starts[1:] + [count]):
        if stop - start < 8:
            raise ValueError("Need at least eight views per scan")
        for i in range(start, stop):
            bucket = {0: "select", 4: "check"}.get((i - start) % 8, "build")
            groups[bucket].append(i)
    return groups


def subset(source, target, starts, keep):
    """Reindex only the builder photos and measured depths, before filling gaps."""
    target.mkdir()
    scan = source / "refined.room"
    frames, _ = read_scan(scan)
    with (source / "frames.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(frames):
        raise ValueError("Frame index and depth count differ")
    with (target / "refined.room").open("xb") as out, (target / "frames.csv").open("x", newline="") as f:
        with scan.open("rb") as data:
            out.write(data.read(44))
        writer = csv.writer(f)
        writer.writerow(["room_index", "depth_sequence", "depth_us", "color_us", "color_file"])
        for j, i in enumerate(keep):
            frame, row = frames[i], rows[i]
            if (int(row["room_index"]) != i or row["color_file"] != f"color_{i}.png"
                    or int(row["depth_sequence"]) != frame["sequence"]):
                raise ValueError(f"Incorrect frame index at {i}")
            out.write(frame.tobytes())
            name = f"color_{j}.png"
            shutil.copyfile(source / row["color_file"], target / name)
            writer.writerow([j, frame["sequence"], row["depth_us"], row["color_us"], name])
    return np.searchsorted(keep, starts).tolist()


def smooth_depth(scan, dest):
    """Suppress isolated depth spikes, keeping holes and large depth steps intact."""
    frames, _ = read_scan(scan)
    with scan.open("rb") as src, dest.open("xb") as out:
        out.write(src.read(44))
        for frame in frames:
            mm = frame["mm"]
            median = cv2.medianBlur(mm, 5)
            change = (mm >= 450) & (median >= 450) & (cv2.absdiff(mm, median) < 80)
            out.write(frame.tobytes()[:104])
            out.write(np.where(change, median, mm).astype("<u2").tobytes())


def confirm_views(scan, starts, dest):
    """Check 4x4 patches against neighbors, without crossing scan boundaries."""
    from functools import lru_cache
    from depth_completion import _anchors
    frames, (fx, fy, cx, cy) = read_scan(scan)
    h, w = frames["mm"].shape[1:]
    v, u = np.indices((h//4, w//4))
    rays = np.stack(((4*u + 1.5 - cx)/fx, (cy - 4*v - 1.5)/fy, np.ones_like(u)), axis=-1)

    @lru_cache(maxsize=7)
    def patches(i):
        mm = frames[i]["mm"]
        return _anchors(np.where((mm >= 450) & (mm <= 4000), mm, 0))[0]

    with scan.open("rb") as src, dest.open("xb") as out:
        out.write(src.read(44))
        for start, stop in zip(starts, starts[1:] + [len(frames)]):
            for i in range(start, stop):
                pose, depth = frames[i]["pose"], patches(i)
                world = (rays * depth[..., None]) @ pose[:, :3].T + pose[:, 3]
                supported = np.zeros(depth.shape, bool)
                for j in range(max(start, i-3), min(stop, i+4)):
                    if j == i:
                        continue
                    other = frames[j]["pose"]
                    x, y, z = np.moveaxis((world - other[:, 3]) @ other[:, :3], -1, 0)
                    # Nearest patch in the other view. Out-of-frame samples get zero.
                    col = (cx + fx*x/np.maximum(z, .1) - 1.5)/4
                    row = (cy - fy*y/np.maximum(z, .1) - 1.5)/4
                    obs = cv2.remap(patches(j), col.astype("f"), row.astype("f"), cv2.INTER_NEAREST)
                    supported |= (z >= .45) & (obs > 0) & (np.abs(obs-z) < .035 + .025*z)
                # Keep original pixel depths on supported surfaces, including thin edges.
                keep = cv2.resize((supported & (depth > 0)).astype("f"), (w, h)) >= .5
                mm = frames[i]["mm"]
                center = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
                keep &= (mm >= 450) & (np.abs(mm - 1000*center) < 40 + .03*mm)
                out.write(frames[i].tobytes()[:104])
                out.write(np.where(keep, mm, 0).astype("<u2").tobytes())


def depths(source, starts, work, method):
    dest = work / (method + ".room")
    if not dest.exists():
        measured = source / "refined.room"
        if method == "planes":
            complete_planes(measured, source, dest, starts)
        elif method == "wide":
            complete_scan(measured, source, dest, "wide")
        elif method == "confirmed":
            confirm_views(depths(source, starts, work, "planes"), starts, dest)
        elif method == "median":
            smooth_depth(depths(source, starts, work, "planes"), dest)
        elif method in RULES:
            stats = compare_sweeps(measured, depths(source, starts, work, "median"),
                                   starts, {method: dest})
            (work / "depth_votes.json").write_text(json.dumps(stats, indent=2))
        else:
            raise ValueError("Unknown depth mode")
    return dest


# First entry is the current reconstruction. Compare both vertex colors and photos.
MODES = {"current": ("planes", True), "standard": ("planes", False),
         "wide": ("wide", True), "median": ("median", True),
         "confirmed": ("confirmed", True)}


def fuse(source, starts, work, mode, *, fine=False):
    method, near = (mode, True) if mode in RULES else MODES[mode]
    scan = depths(source, starts, work, method)
    obj = work / (mode + ("_fine.obj" if fine else ".obj"))
    command = [BIN / "atlas_room.exe", scan, obj, "--rgb", source, "--min-depth-cm", "45"]
    if near:
        command.append("--preserve-near")
    if fine:
        command.append("--fine")
    subprocess.run(command, check=True, env=dict(os.environ, OMP_NUM_THREADS="4"))
    return scan, read_obj(obj, with_colors=True)


def inputs(source):
    count = len(camera_path(source / "refined.room")["poses"])
    info = json.loads((source / "alignment.json").read_text())
    starts = [s["start"] for s in info["scans"]]
    return starts, partition(starts, count)


def render(mesh, camera, indices, styles, folder):
    """Use exactly the viewer's texture sampling and depth buffer."""
    for name, data in mesh.items():
        data.tofile(folder / name)
    config = dict(camera, indices=indices, styles=styles, atlasWidth=mesh["atlas"].shape[1])
    (folder / "camera.json").write_text(json.dumps(config, allow_nan=False))
    subprocess.run(["node", Path(__file__).with_name("render_views.cjs"), folder], check=True)


def edge_match(photo, image, visible):
    # Avoid counting the outline of a hole as a real edge. Missing edges in
    # the reference photo still count against recall.
    def edges(rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 45, 100, L2gradient=True) > 0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    def hits(a, b):
        return np.count_nonzero(a & (cv2.dilate(b.astype(np.uint8), kernel) > 0))

    reference = edges(photo)
    interior = cv2.erode(visible.astype(np.uint8), np.ones((7, 7), np.uint8))
    predicted = edges(image) & (interior > 0)
    if not reference.any() and not predicted.any():
        return float(visible.mean())
    precision = hits(predicted, reference) / max(1, predicted.sum())
    recall = hits(reference, predicted) / max(1, reference.sum())
    return float(2 * precision * recall / max(1e-12, precision + recall))


def measure(photo, mm, image, inv):
    visible = inv > 0
    valid = (mm >= 450) & (mm <= 4000)
    if not valid.any():
        raise ValueError("No usable measured depth in an evaluation view")
    both = visible & valid
    delta = np.abs(1000. / inv[both] - mm[both])
    # All valid sensor pixels enter the denominator, including missed surfaces.
    agreement = np.count_nonzero(delta <= 60) / valid.sum()
    error = cv2.absdiff(image, photo)[visible].mean() if visible.any() else 255.
    return dict(rgb_error=float(error), edge=edge_match(photo, image, visible),
                depth=float(agreement), coverage=float(visible.mean()),
                depth_mae_mm=float(delta.mean()) if delta.size else None)


def summarize(rows):
    values = {}
    for key in rows[0]:
        good = [r[key] for r in rows if r[key] is not None]
        values[key] = float(np.mean(good)) if good else None
    # Fixed before ranking. Favor geometry over color and raw coverage.
    values["score"] = 100 * (.40 * values["depth"] + .30 * values["edge"]
                             + .20 * (1 - values["rgb_error"]/255) + .10 * values["coverage"])
    return values


def evaluate(source, mesh, indices, styles, preview=None):
    frames, _ = read_scan(source / "refined.room")
    camera = camera_path(source / "refined.room")
    shape = (camera["height"], camera["width"])
    rows = {style: [] for style in styles}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        render(mesh, camera, indices, styles, root)
        for i in indices:
            photo = cv2.imread(str(source / f"color_{i}.png"))
            if photo is None or photo.shape[:2] != shape:
                raise ValueError(f"Missing or misaligned photo {i}")
            photo = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
            inv = np.fromfile(root / f"{i}.inv", "<f4").reshape(shape)
            for style in styles:
                image = np.fromfile(root / f"{i}.{style}", np.uint8).reshape(*shape, 3)
                image[inv == 0] = 0
                rows[style].append(measure(photo, frames[i]["mm"], image, inv))
                if preview:
                    image[inv == 0] = (21, 38, 56)
                    cv2.imwrite(str(preview / f"{style}_{i}.png"), image[:, :, ::-1])
    return {style: dict(mean=summarize(data), views=dict(zip(indices, data)))
            for style, data in rows.items()}


def build_candidate(source, starts, work, mode):
    scan, (mesh, colors) = fuse(source, starts, work, mode)
    mapped, rgb, uv, atlas = texture_mesh(mesh, colors, scan, source)
    return dict(xyz=mapped[0], normals=mapped[1], faces=mapped[2], colors=rgb, uv=uv, atlas=atlas)


def select(source, groups, builder, cross_scan=False):
    results = {}
    for mode in (["median", *RULES] if cross_scan else MODES):
        print("Evaluating", mode, flush=True)
        mesh = builder(mode)
        styles = ["photos"] if cross_scan else ["photos", "fused"]
        scores = evaluate(source, mesh, groups["select"], styles)
        for style, record in scores.items():
            results[mode + "_" + style] = record
            print(mode, style, record["mean"], flush=True)
        del mesh
    winner = max(results, key=lambda name: results[name]["mean"]["score"])
    return results, winner


BASELINE = "current_photos"


def check(source, groups, winner, builder, output, baseline=BASELINE):
    # Freeze the choice before reading check views. Only compare against baseline.
    checks = {}
    for name in dict.fromkeys([baseline, winner]):
        mode, style = name.split("_")
        preview = output / name
        preview.mkdir()
        checks[name] = evaluate(source, builder(mode), groups["check"], [style], preview)[style]
    return checks


def rebuild(source, starts, winner, output, *, fine=False, texture_views=None, table_mib=80):
    mode, style = winner.split("_")
    scan, (mesh, colors) = fuse(source, starts, output, mode, fine=fine)
    texture = None
    if style == "photos":
        indices = None
        if texture_views is not None:
            count = len(camera_path(scan)["poses"])
            if not 1 <= texture_views <= count:
                raise ValueError("Texture view count must be between 1 and the number of poses")
            indices = np.linspace(0, count-1, texture_views, dtype=int)
        mesh, colors, uv, atlas = texture_mesh(mesh, colors, scan, source, indices, table_mib=table_mib)
        texture = uv, atlas
    write_viewer(mesh, output / "viewer.html", colors=colors, scan=scan,
                 scan_starts=starts, room=True, texture=texture)


def tune(source, output, cross_scan=False):
    """Accept a completed multi-scan color_room output with original aligned photos."""
    if not shutil.which("node"):
        raise ValueError("Install Node.js for the camera renderer")
    starts, groups = inputs(source)
    if cross_scan and len(starts) < 2:
        raise ValueError("Cross-scan tuning needs at least two sweeps")
    output.mkdir()
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp)
        train = work / "train"
        cuts = subset(source, train, starts, groups["build"])
        report = dict(groups=groups)
        if cross_scan:
            # Use only the build split for both the original and the voting cameras.
            targets = {rule: work / (rule + ".room") for rule in RULES}
            report["build_votes"] = compare_sweeps(train / "refined.room",
                                                    depths(train, cuts, work, "median"),
                                                    cuts, targets)

        def builder(mode):
            cache = work / (mode + ".npz")
            if not cache.exists():
                data = build_candidate(train, cuts, work, mode)
                np.savez(cache, **data)
                return data
            with np.load(cache) as saved:
                return dict(saved)

        results, winner = select(source, groups, builder, cross_scan)
        print("Selected", winner, flush=True)
        baseline = "median_photos" if cross_scan else BASELINE
        checks = check(source, groups, winner, builder, output, baseline)
        for name, record in checks.items():
            print("Check", name, record["mean"], flush=True)
    report.update(selection=results, winner=winner, check=checks)
    (output / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    rebuild(source, starts, winner, output)
    print("Viewer", output / "viewer.html")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Aligned multi-scan model folder from color_room.py")
    parser.add_argument("output", type=Path, help="New folder for the scores and rebuilt model")
    parser.add_argument("--cross-scan", action="store_true",
                        help="Compare depth agreement rules with the median-filtered photo model")
    args = parser.parse_args()
    try:
        tune(args.source, args.output, args.cross_scan)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
