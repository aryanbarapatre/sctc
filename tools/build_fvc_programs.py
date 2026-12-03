"""Build the FVC-onGoing console programs enroll.exe and match.exe (32-bit Win32, PE32).

The programs are the C port in fvc/ of the SCTC verification route.  They need
the NIST NBIS MINDTCT executable next to them (verified by SHA-256 at run time);
it is copied from --mindtct.  Compiler: 32-bit MinGW GCC.  SSE2 double precision
without fused multiply-add keeps the arithmetic IEEE-754 binary64, like NumPy.

Usage:  python tools/build_fvc_programs.py --mindtct PATH [--gcc gcc] [--out build/fvc]
Writes <out>/enroll.exe, match.exe, fvc_test.exe (parity harness), mindtct.exe and BUILD_INFO.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "fvc"
LIBRARY = ["numeric.c", "minutiae.c", "rch.c", "template.c", "matcher.c", "lsap.c", "image.c", "jpeg.c",
           "sha256.c", "platform_win.c"]
PROGRAMS = {"enroll.exe": "enroll_main.c", "match.exe": "match_main.c", "fvc_test.exe": "fvc_test.c"}
CFLAGS = ["-std=c99", "-O2", "-march=pentium4", "-msse2", "-mfpmath=sse", "-ffp-contract=off", "-Wall", "-Wextra",
          "-Wno-unused-parameter", "-D__USE_MINGW_ANSI_STDIO=1"]
LDFLAGS = ["-static", "-static-libgcc", "-s", "-lshell32"]
MINDTCT_SHA256 = "3fb6447c46ebace2bfd741f643fa24b616ba7bb2bc436244b97543ed05d56213"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def machine(path: Path) -> str:
    data = path.read_bytes()
    offset = struct.unpack_from("<I", data, 0x3C)[0]
    return {0x14C: "x86 (PE32, Win32)", 0x8664: "AMD64 (PE32+)"}.get(struct.unpack_from("<H", data, offset + 4)[0], "?")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mindtct", required=True, type=Path)
    parser.add_argument("--gcc", default="gcc")
    parser.add_argument("--out", default=ROOT / "build" / "fvc", type=Path)
    args = parser.parse_args()
    if sha256(args.mindtct) != MINDTCT_SHA256:
        raise SystemExit("MINDTCT binary does not match the pinned SHA-256")
    target = subprocess.run([args.gcc, "-dumpmachine"], capture_output=True, text=True, check=True).stdout.strip()
    version = subprocess.run([args.gcc, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    if not target.startswith(("mingw32", "i686", "i586", "i386")):
        raise SystemExit(f"a 32-bit MinGW compiler is required (got {target})")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, main_file in PROGRAMS.items():
        command = [args.gcc, *CFLAGS, "-o", str(args.out / name), main_file, *LIBRARY, *LDFLAGS]
        subprocess.run(command, cwd=SRC, check=True)
    shutil.copyfile(args.mindtct, args.out / "mindtct.exe")
    info = {"compiler": version, "target": target, "cflags": CFLAGS, "ldflags": LDFLAGS,
            "sources": {f: sha256(SRC / f) for f in sorted(p.name for p in SRC.glob("*.[ch]"))},
            "binaries": {p.name: {"sha256": sha256(p), "machine": machine(p), "bytes": p.stat().st_size}
                         for p in sorted(args.out.glob("*.exe"))}}
    (args.out / "BUILD_INFO.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info["binaries"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
