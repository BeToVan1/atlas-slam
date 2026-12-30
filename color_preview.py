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


def render(folder):
    depth, color = folder / "depth.atlas", folder / "color.png"
    output = folder / "preview.html"
    if output.exists():
        raise FileExistsError(f"Preview already exists at {output}")
    with Image.open(color) as image:
        width, height = image.size
    # A single pose is intentional. Only the first frame has a matching photo.
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        mesh = Path(temp) / "snapshot.obj"
        subprocess.run([BIN / "atlas_surface.exe", depth, mesh, "0", "0",
                        str(width), str(height), "0.45", "3.5"], check=True)
        export(mesh, output, rgb=color, reference=depth)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path,
                        help="Existing color capture folder. Omit to use the camera.")
    args = parser.parse_args()
    folder = args.folder
    try:
        if folder is None:
            folder = ROOT / "recordings" / datetime.now().strftime("color_%Y%m%d_%H%M%S_%f")
            subprocess.run([BIN / "atlas_color.exe", folder], check=True)
        print("Open", render(folder).resolve())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Could not create preview in {folder}\n{error}\n")
