"""Record with the live tracker, then reconstruct a room and open its local viewer."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import webbrowser

from surface_view import export

ROOT = Path(__file__).resolve().parent
BIN = ROOT / "build/live/Release"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--demo", action="store_true", help="Use the simulated room and known poses")
    source.add_argument("--rebuild", type=Path, help="Reconstruct an existing .room recording")
    parser.add_argument("--add-scan", type=Path, nargs=2, action="append", metavar=("MOVING", "TRANSFORM"),
                        help="Repeat for each extra .room with its transform into the reference scan")
    parser.add_argument("--pivot", action="store_true",
                        help="For turns in place only. Fix position during reconstruction and retain rotation.")
    parser.add_argument("--panorama", action="store_true",
                        help="For --pivot scans, mesh the median distance along each direction directly")
    parser.add_argument("--preserve-near", action="store_true",
                        help="Use consensus and weaken free-space updates to retain nearby surfaces")
    parser.add_argument("--consensus", action="store_true",
                        help="Check depth against neighboring views before fusing overlapping scans")
    parser.add_argument("--sparse", action="store_true",
                        help="Use foreground-weighted blocks near confirmed surfaces (2 cm, or 1 cm with --fine)")
    parser.add_argument("--fine", action="store_true",
                        help="Use 2 cm voxels for dense fusion or 1 cm with --sparse")
    parser.add_argument("--min-depth-cm", type=int, metavar="N",
                        help="Ignore closer readings during reconstruction only (25 to 400 cm, e.g. 50)")
    parser.add_argument("--moving-min-depth-cm", type=int, metavar="N",
                        help="Override the depth cutoff for all added scans (25 to 400 cm)")
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    if args.add_scan and (not args.rebuild or args.panorama):
        parser.error("--add-scan requires --rebuild and TSDF fusion")
    if args.moving_min_depth_cm is not None and (not args.add_scan or not 25 <= args.moving_min_depth_cm <= 400):
        parser.error("--moving-min-depth-cm requires --add-scan and a value from 25 to 400")
    if args.min_depth_cm is not None and not 25 <= args.min_depth_cm <= 400:
        parser.error("--min-depth-cm requires an integer from 25 to 400")
    if args.pivot and args.demo:
        parser.error("The demo camera moves between positions. Use --pivot only for turns in place.")
    if args.sparse and (args.panorama or args.consensus or args.preserve_near):
        parser.error("--sparse already includes consensus and foreground weighting. Choose one fusion mode.")
    if args.panorama and (not args.pivot or args.fine or args.consensus or args.preserve_near):
        parser.error("Use --panorama with --pivot alone, without TSDF options")
    folder = ROOT / "recordings"
    folder.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base = folder / (("simulated_" if args.demo else "room_") + stamp)
    scan = args.rebuild or base.with_suffix(".room")
    tool = BIN / "atlas_room.exe"
    if not tool.is_file():
        parser.error("Build atlas_room in build/live, Release configuration")
    env = dict(os.environ, OMP_NUM_THREADS="4")
    print(f"Depth and camera poses: {scan}", flush=True)
    if args.demo:
        subprocess.run([tool, "--demo", scan], check=True, env=env)
    elif not args.rebuild:
        if args.pivot:
            print("Keep the camera in place and turn slowly. The live preview still shows tracked motion.")
        else:
            print("Move slowly with overlapping views.")
        print("Press Esc to finish and build the mesh.", flush=True)
        subprocess.run([sys.executable, ROOT / "live_map.py", "--room", scan,
                        "--max-depth", "4", "--min-frames", "3", "--confirm-window", "5"],
                       check=True, env=env)
    obj, html = base.with_suffix(".obj"), base.with_suffix(".html")
    command = [tool, scan, obj]
    if args.add_scan:
        for pair in args.add_scan:
            command.extend(["--add-scan", *pair])
        if args.moving_min_depth_cm is not None:
            command.extend(["--moving-min-depth-cm", str(args.moving_min_depth_cm)])
    if args.sparse:
        command.append("--sparse")
    elif args.preserve_near:
        command.append("--preserve-near")
    elif args.consensus:
        command.append("--consensus")
    if args.pivot:
        command.append("--pivot")
    if args.panorama:
        command.append("--panorama")
    if args.fine:
        command.append("--fine")
    if args.min_depth_cm is not None:
        command.extend(["--min-depth-cm", str(args.min_depth_cm)])
    subprocess.run(command, check=True, env=env)
    with scan.open("rb") as f:
        simulated = f.read(4) == b"ATS1"
    export(obj, html, room=True, simulated=simulated, scan=scan, pivot=args.pivot, additional=args.add_scan)
    print(f"Mesh: {obj}\nViewer: {html}")
    if not args.no_open:
        webbrowser.open(html.as_uri())


if __name__ == "__main__":
    try:
        main()
    except (subprocess.CalledProcessError, OSError, ValueError) as error:
        sys.exit(f"Room reconstruction stopped. {error}")
