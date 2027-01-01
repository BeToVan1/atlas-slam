"""Reconstruct one or more overlapping RGB-D keyframe folders and open the offline viewer."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import webbrowser

from room_scan import BIN
from surface_view import read_obj, write_viewer


def reconstruct(folder, output, *, additional=(), fine=False, depth_fill=None, photo_detail=False,
                flat_patch=None, preserve_near=False):
    """Refine poses from measured frames before optionally estimating missing depths."""
    folders = [folder, *additional]
    if len(set(f.resolve() for f in folders)) != len(folders):
        raise ValueError("Select each recording only once")
    for source in folders:
        if not (source / "depth.room").is_file() or not (source / "frames.csv").is_file():
            raise ValueError(f"Expected an ATLAS RGB-D folder with depth.room and frames.csv in {source}")
    refine, fuse = BIN / "atlas_refine.exe", BIN / "atlas_room.exe"
    if not refine.is_file() or not fuse.is_file():
        raise FileNotFoundError("Build atlas_refine and atlas_room in build/live, Release configuration")
    output.mkdir()
    scan = output / "refined.room"
    obj = output / "model.obj"
    viewer = output / "viewer.html"
    env = dict(os.environ, OMP_NUM_THREADS="4")
    starts = None
    if additional:
        try:
            from multi_scan import combine
        except ImportError as error:
            raise ValueError("Multi-scan alignment requires opencv-python") from error
        # Separate recordings have independent origins and sequence numbers.
        sources = output / "sources"
        sources.mkdir()
        paths = [sources / f"{i}.room" for i in range(len(folders))]
        for source, path in zip(folders, paths):
            print("Refining", source, flush=True)
            subprocess.run([refine, source, path], check=True, env=env)
        starts = combine(folders, paths, output)
        folder = output  # Reindexed photos follow the new combined camera path.
    else:
        subprocess.run([refine, folder, scan], check=True, env=env)
    if depth_fill:
        try:
            from depth_completion import complete_scan
        except ImportError as error:
            raise ValueError("Depth completion requires opencv-python and scipy") from error
        completed = output / "estimated.room"
        if depth_fill == "planes":
            from plane_completion import complete_planes
            complete_planes(scan, folder, completed, starts)
        else:
            complete_scan(scan, folder, completed, depth_fill)
        scan = completed
        print(f"Using estimated depths ({depth_fill}). Original measurements remain in refined.room.")
    if flat_patch:
        try:
            from flat_patch import patch_scan
        except ImportError as error:
            raise ValueError("Flat patches require opencv-python and scipy") from error
        patched = output / "patched.room"
        views = patch_scan(output / "refined.room", scan, patched, flat_patch[0], flat_patch[1:])
        scan = patched
        print(f"Manual plane estimate in views {views}. Original measurements remain in refined.room.")
    command = [fuse, scan, obj, "--rgb", folder, "--min-depth-cm", "45"]
    if fine:
        command.append("--fine")
    if preserve_near:
        command.append("--preserve-near")
    subprocess.run(command, check=True, env=env)
    mesh, colors = read_obj(obj, with_colors=True)
    texture = None
    if photo_detail:
        try:
            from room_texture import texture_mesh
        except ImportError as error:
            raise ValueError("Photo detail requires opencv-python and scipy") from error
        mesh, colors, uv, atlas = texture_mesh(mesh, colors, scan, folder)
        texture = uv, atlas
    write_viewer(mesh, viewer, colors=colors, room=True, scan=scan, texture=texture,
                 scan_starts=starts)
    return viewer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder saved by atlas_keyframes")
    parser.add_argument("additional", type=Path, nargs="*",
                        help="Overlapping recordings to align into the first folder's coordinates")
    parser.add_argument("--fine", action="store_true", help="Use 1 cm voxels instead of 2 cm")
    parser.add_argument("--preserve-near", action="store_true",
                        help="Give distant readings less weight when clearing foreground surfaces. "
                             "May also retain stray objects.")
    parser.add_argument("--depth-fill", choices=("careful", "wide", "planes"),
                        help="Estimate missing depths. Planes also smooths supported flat regions "
                             "on a separate copy (requires SciPy and OpenCV)")
    parser.add_argument("--no-open", action="store_true", help="Save without launching the viewer")
    parser.add_argument("--flat-patch", type=int, nargs=9,
                        metavar=("VIEW", "X1", "Y1", "X2", "Y2", "X3", "Y3", "X4", "Y4"),
                        help="Estimate one solid flat surface using a 1-based view and four pixel corners in order")
    parser.add_argument("--photo-detail", action="store_true",
                        help="Embed visible photo patches in the viewer (requires SciPy and OpenCV)")
    args = parser.parse_args()
    output = args.folder / datetime.now().strftime("model_%Y%m%d_%H%M%S_%f")
    try:
        page = reconstruct(args.folder, output, additional=args.additional,
                           fine=args.fine, depth_fill=args.depth_fill,
                           photo_detail=args.photo_detail, flat_patch=args.flat_patch,
                           preserve_near=args.preserve_near).resolve()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Could not reconstruct the scan. {error}\n")
    print("Viewer", page)
    if not args.no_open:
        webbrowser.open(page.as_uri())
