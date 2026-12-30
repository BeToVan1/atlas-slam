"""Bundle the Windows Release recorder and its DLLs for a second PC."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="ATLAS Release directory with Open3D and DepthAI")
    parser.add_argument("runtime", type=Path, help="Folder containing the x64 VC++ and OpenMP runtime DLLs")
    parser.add_argument("output", type=Path, help="New ZIP file")
    parser.add_argument("--color-only", action="store_true", help="Bundle just the stationary color recorder")
    args = parser.parse_args()

    # Select only the recorder and known dependencies. Never package user scans.
    binaries = ("atlas_color.exe",) if args.color_only else ("atlas_track.exe", "Open3D.dll", "tbb12.dll")
    files = [args.release / name for name in (
        *binaries, "depthai-core.dll", "dynamic_calibration.dll", "libusb-1.0.dll",
    )]
    opencv = list(args.release.glob("opencv_world*[0-9].dll"))
    if len(opencv) != 1:
        parser.error("Expected one Release opencv_world DLL")
    files.extend(opencv)
    files.extend(args.runtime / name for name in (
        "concrt140.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
        "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll", "vcomp140.dll",
        "vcruntime140.dll", "vcruntime140_1.dll",
    ))
    for path in files:
        if not path.is_file():
            parser.error(f"Missing dependency {path}")
    with ZipFile(args.output, "x", ZIP_DEFLATED, compresslevel=3) as bundle:
        launchers = ("Color.cmd",) if args.color_only else ("Record.cmd", "Pivot.cmd")
        for name in launchers:
            launcher = Path(__file__).with_name(name).read_text(encoding="ascii")
            bundle.writestr("ATLAS/" + name, launcher.replace("\n", "\r\n"))
        for path in files:
            bundle.write(path, "ATLAS/bin/" + path.name)


if __name__ == "__main__":
    main()
