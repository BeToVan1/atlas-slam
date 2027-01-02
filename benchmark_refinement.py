"""Compare reprojection limits and voxel sizes on identical RGB-D view splits."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from multi_scan import read_scan
from plane_completion import complete_planes
from refine_alignment import cross_matches, refine_poses, save_poses
from room_texture import texture_mesh
from tune_room import evaluate, fuse, inputs, subset


def score_mesh(source, train, cuts, work, groups, indices, fine, table_mib):
    scan, (mesh, colors) = fuse(train, cuts, work, "blend", fine=fine)
    mapped, rgb, uv, atlas = texture_mesh(mesh, colors, scan, train, indices, table_mib=table_mib)
    data = dict(xyz=mapped[0], normals=mapped[1], faces=mapped[2], colors=rgb, uv=uv, atlas=atlas)
    scores = {"triangles": len(mapped[2])}
    for split in ("select", "check"):
        scores[split] = evaluate(source, data, groups[split], ["photos"])["photos"]
    return scores


def compare(source, output, *, views=42, table_mib=512):
    starts, groups = inputs(source)
    if views < 1 or table_mib < 1:
        raise ValueError("Texture count and memory budget must be positive")
    frames, lens = read_scan(source / "refined.room")
    build = groups["build"]
    indices = np.linspace(0, len(build)-1, min(views, len(build)), dtype=int)
    matches = cross_matches(source, frames, lens, starts, build)
    output.mkdir()
    report = dict(groups=groups, texture_views=np.asarray(build)[indices].tolist(), trials={})
    for limit in (25, 100, 250):
        # Restart at the same poses with the same feature correspondences.
        poses, stats = refine_poses(frames["pose"], starts, matches, lens=lens,
                                    max_evaluations=limit)
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            work = Path(tmp)
            aligned, train = work / "aligned", work / "train"
            save_poses(source, aligned, frames, poses, stats)
            cuts = subset(aligned, train, starts, build)
            complete_planes(train / "refined.room", train, work / "planes.room",
                            cuts, fill_mode="extended")
            # Reuse the same depth file for both resolutions at the baseline limit.
            for fine in ([False, True] if limit == 25 else [False]):
                name = f"{limit}eval_{1 if fine else 2}cm"
                scores = score_mesh(aligned, train, cuts, work, groups, indices, fine, table_mib)
                report["trials"][name] = dict(solver=stats, **scores)
                print(name, scores["check"]["mean"], flush=True)
                (output / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Jointly aligned room before pixel refinement")
    parser.add_argument("output", type=Path, help="New directory for the scores")
    parser.add_argument("--views", type=int, default=42, help="Fixed texture count (default 42)")
    parser.add_argument("--table-mib", type=int, default=512,
                        help="Budget per texture score table. Several tables coexist")
    args = parser.parse_args()
    compare(args.source, args.output, views=args.views, table_mib=args.table_mib)
