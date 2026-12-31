"""Reconstruct a recorded RGB-D keyframe folder and open the offline viewer."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import webbrowser

from room_scan import BIN
from surface_view import read_obj, write_viewer


def reconstruct(folder, output, *, fine=False):
    """Keep the original recording intact and put all three results together."""
    if not (folder / "depth.room").is_file() or not (folder / "frames.csv").is_file():
        raise ValueError("Choose an ATLAS RGB-D keyframe folder with depth.room and frames.csv")
    refine, fuse = BIN / "atlas_refine.exe", BIN / "atlas_room.exe"
    if not refine.is_file() or not fuse.is_file():
        raise FileNotFoundError("Build atlas_refine and atlas_room in build/live, Release configuration")
    output.mkdir()
    scan = output / "refined.room"
    obj = output / "model.obj"
    viewer = output / "viewer.html"
    env = dict(os.environ, OMP_NUM_THREADS="4")
    subprocess.run([refine, folder, scan], check=True, env=env)
    command = [fuse, scan, obj, "--rgb", folder, "--min-depth-cm", "45"]
    if fine:
        command.append("--fine")
    subprocess.run(command, check=True, env=env)
    mesh, colors = read_obj(obj, with_colors=True)
    write_viewer(mesh, viewer, colors=colors, room=True, scan=scan)
    return viewer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder saved by atlas_keyframes")
    parser.add_argument("--fine", action="store_true", help="Use 1 cm voxels instead of 2 cm")
    parser.add_argument("--no-open", action="store_true", help="Save without launching the viewer")
    args = parser.parse_args()
    output = args.folder / datetime.now().strftime("model_%Y%m%d_%H%M%S_%f")
    try:
        page = reconstruct(args.folder, output, fine=args.fine).resolve()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Could not reconstruct the scan. {error}\n")
    print("Viewer", page)
    if not args.no_open:
        webbrowser.open(page.as_uri())
