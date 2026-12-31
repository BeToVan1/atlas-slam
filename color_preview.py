"""Capture a stationary OAK view, or render a folder copied from the laptop."""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import tempfile

from PIL import Image

from surface_view import export


ROOT = Path(__file__).resolve().parent
BIN = ROOT / "build/live/Release"


def build_surface(folder, mesh, *, adaptive_edges, adaptive_consensus, adaptive_neighbors,
                  fill_small_gaps=False, crop=None):
    with Image.open(folder / "color.png") as image:
        width, height = image.size
    bounds = crop if crop is not None else (0, 0, width, height)
    command = [BIN / "atlas_surface.exe", folder / "depth.atlas", mesh,
               *map(str, bounds), "0.45", "3.5"]
    if adaptive_edges:
        command.append("--adaptive-edges")
    if adaptive_consensus:
        command.append("--adaptive-consensus")
    if adaptive_neighbors:
        command.append("--adaptive-neighbors")
    if fill_small_gaps:
        command.append("--fill-small-gaps")
    subprocess.run(command, check=True)


def render(folder, *, adaptive_edges=False, adaptive_consensus=False, adaptive_neighbors=False,
           fill_small_gaps=False):
    depth, color = folder / "depth.atlas", folder / "color.png"
    # Keep the original filenames and give each additional experiment its own output.
    suffix = "_adaptive" if adaptive_edges else ""
    if adaptive_consensus:
        suffix += "_consensus"
    if adaptive_neighbors:
        suffix += "_neighbors"
    if fill_small_gaps:
        suffix += "_gaps"
    output = folder / f"preview{suffix}.html"
    if output.exists():
        raise FileExistsError(f"Preview already exists at {output}")
    # A single pose is intentional. Only the first frame has a matching photo.
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        mesh = Path(temp) / "snapshot.obj"
        build_surface(folder, mesh, adaptive_edges=adaptive_edges,
                      adaptive_consensus=adaptive_consensus, adaptive_neighbors=adaptive_neighbors,
                      fill_small_gaps=fill_small_gaps)
        export(mesh, output, rgb=color, reference=depth)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptive-edges", action="store_true",
                        help="Scale the triangle depth limit with distance")
    parser.add_argument("--adaptive-consensus", action="store_true",
                        help="Scale the tolerance for repeated measurements of one pixel")
    parser.add_argument("--adaptive-neighbors", action="store_true",
                        help="Scale the tolerance for neighboring pixels")
    parser.add_argument("--fill-small-gaps", action="store_true",
                        help="Interpolate gaps up to six pixels between similar depths")
    parser.add_argument("folder", nargs="?", type=Path,
                        help="Existing color capture folder. Omit to use the camera.")
    args = parser.parse_args()
    folder = args.folder
    try:
        if folder is None:
            folder = ROOT / "recordings" / datetime.now().strftime("color_%Y%m%d_%H%M%S_%f")
            subprocess.run([BIN / "atlas_color.exe", folder], check=True)
        output = render(folder, adaptive_edges=args.adaptive_edges,
                        adaptive_consensus=args.adaptive_consensus,
                        adaptive_neighbors=args.adaptive_neighbors, fill_small_gaps=args.fill_small_gaps)
        print("Open", output.resolve())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Could not create preview in {folder}\n{error}\n")
