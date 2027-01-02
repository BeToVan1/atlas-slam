"""Measure gap filling by hiding patches in the build views of an aligned room."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from multi_scan import read_scan
from plane_completion import complete_planes
from room_texture import texture_capacity, texture_mesh
from tune_room import depths, evaluate, fuse, inputs, read_obj, rebuild, subset

MODES = ("wide", "farther", "extended")


def patch_mask(shape, index):
    """One 16, 40 and 80 pixel square per view. Locations ignore measured depth."""
    h, w = shape
    if h < 80 or w < 240:
        raise ValueError("The patch test needs images of at least 240 x 80")
    rng = np.random.default_rng(index)
    mask = np.zeros(shape, dtype=np.uint8)
    for lane, side in enumerate(rng.permutation([16, 40, 80])):
        x = rng.integers(lane*w//3, (lane+1)*w//3 - side + 1)
        y = rng.integers(0, h - side + 1)
        mask[y:y+side, x:x+side] = side
    return mask


def hide(original, scan):
    """Remove whole patches in a separate file, preserving original poses and timing."""
    frames, _ = read_scan(original)
    with original.open("rb") as src, scan.open("xb") as dest:
        dest.write(src.read(44))
        for i, row in enumerate(frames):
            frame = row.copy()
            frame["mm"][patch_mask(frame["mm"].shape, i) > 0] = 0
            dest.write(frame.tobytes())


def score(original, predicted):
    """Report both the number recovered and accuracy among recovered samples."""
    raw, _ = read_scan(original)
    filled, _ = read_scan(predicted)
    totals = {side: dict(hidden=0, filled=0, within_60mm=0, error_sum_mm=0)
              for side in (16, 40, 80)}
    for i, (mm, estimate) in enumerate(zip(raw["mm"], filled["mm"], strict=True)):
        mask = patch_mask(mm.shape, i)
        valid = (mm >= 450) & (mm <= 4000)
        for side, row in totals.items():
            known = (mask == side) & valid
            use = known & (estimate >= 450) & (estimate <= 4000)
            error = np.abs(estimate[use].astype(int) - mm[use])
            row["hidden"] += int(known.sum())
            row["filled"] += len(error)
            row["within_60mm"] += int((error <= 60).sum())
            row["error_sum_mm"] += int(error.sum())
    for row in totals.values():
        total = row.pop("error_sum_mm")
        row["mae_mm"] = total / row["filled"] if row["filled"] else None
    return totals


def audit(source, work, mode="wide"):
    starts, groups = inputs(source)
    train = work / "train"
    cuts = subset(source, train, starts, groups["build"])
    original = work / "original.room"
    # Only rename the temporary subset. The source recording stays untouched.
    (train / "refined.room").rename(original)
    hide(original, train / "refined.room")
    complete_planes(train / "refined.room", train, work / "planes.room", cuts, fill_mode=mode)
    return score(original, depths(train, cuts, work, "blend"))


def compare(source, output):
    """Choose the fill limits using selection views, then check against wide."""
    starts, groups = inputs(source)
    output.mkdir()
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp)
        train = work / "train"
        cuts = subset(source, train, starts, groups["build"])
        raw = train / "refined.room"
        h, w = read_scan(raw)[0]["mm"].shape[1:]
        count = len(groups["build"])
        for mode in MODES:
            folder = work / mode
            folder.mkdir()
            complete_planes(raw, train, folder / "planes.room", cuts, fill_mode=mode)
            _, (mesh, _) = fuse(train, cuts, folder, "blend")
            # A larger mesh normally gets fewer photos. Keep the same indices
            # across candidates so changing depth cannot change the photo set.
            count = min(count, texture_capacity(len(mesh[2]), w, h))
        indices = np.linspace(0, len(groups["build"])-1, count, dtype=int)
        selection = {}
        for mode in MODES:
            folder = work / mode
            mesh, colors = read_obj(folder / "blend.obj", with_colors=True)
            mapped, rgb, uv, atlas = texture_mesh(mesh, colors, folder / "blend.room", train, indices)
            data = dict(xyz=mapped[0], normals=mapped[1], faces=mapped[2], colors=rgb, uv=uv, atlas=atlas)
            selection[mode] = evaluate(source, data, groups["select"], ["photos"])["photos"]
            np.savez(folder / "candidate.npz", **data)
        winner = max(selection, key=lambda m: selection[m]["mean"]["score"])
        checks = {}
        for mode in dict.fromkeys(["wide", winner]):
            with np.load(work / mode / "candidate.npz") as saved:
                checks[mode] = evaluate(source, dict(saved), groups["check"], ["photos"])["photos"]
        report = dict(groups=groups, texture_views=np.asarray(groups["build"])[indices].tolist(),
                      selection=selection, winner=winner, check=checks)
        (output / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    complete_planes(source / "refined.room", source, output / "planes.room", starts, fill_mode=winner)
    rebuild(source, starts, "blend_photos", output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Aligned multi-scan RGB-D model folder")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--mode", choices=MODES, default="wide", help="Fill mode for the patch test")
    action.add_argument("--compare", type=Path, help="Compare fill modes and rebuild in a new folder")
    args = parser.parse_args()
    if args.compare:
        result = compare(args.source, args.compare)
        print("Selected", result["winner"])
        for name, scores in result["check"].items():
            print(name, scores["mean"])
        print("Viewer", args.compare / "viewer.html")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            print(json.dumps(audit(args.source, Path(tmp), args.mode), indent=2))
