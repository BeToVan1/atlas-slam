"""Bundle the Windows Release recorder and its DLLs for a second PC."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="ATLAS Release directory with Open3D and DepthAI")
    parser.add_argument("runtime", type=Path, help="Folder containing the x64 VC++ and OpenMP runtime DLLs")
    parser.add_argument("output", type=Path, help="New ZIP file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--color-only", action="store_true", help="Bundle just the stationary color recorder")
    mode.add_argument("--keyframes-only", action="store_true", help="Bundle the moving RGB-D recorder")
    args = parser.parse_args()

    # Select only the recorder and known dependencies. Never package user scans.
    if args.color_only:
        binaries, launchers = ("atlas_color.exe",), ("Color.cmd",)
    else:
        recorder = "atlas_keyframes.exe" if args.keyframes_only else "atlas_track.exe"
        binaries = (recorder, "Open3D.dll", "tbb12.dll")
        launchers = ("Keyframes.cmd", "Chair.cmd") if args.keyframes_only else ("Record.cmd", "Pivot.cmd")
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
    with ZipFile(args.output, "x", ZIP_DEFLATED, compresslevel=9 if args.keyframes_only else 3) as bundle:
        for name in launchers:
            launcher = Path(__file__).with_name(name).read_text(encoding="ascii")
            bundle.writestr("ATLAS/" + name, launcher.replace("\n", "\r\n"))
        for path in files:
            bundle.write(path, "ATLAS/bin/" + path.name)


if __name__ == "__main__":
    main()
