"""Offline inventory and syntax check. Does not import IrisTensor or train."""
from pathlib import Path
import argparse
import ast
import struct
import sys
from zipfile import ZipFile

sys.dont_write_bytecode = True
from compile_shaders import variants

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "iristensor"
SHADERS = PACKAGE / "shaders"


def require(check, message):
    if not check:
        raise SystemExit(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, help="also compare an existing wheel to the source")
    options = parser.parse_args()
    sources = sorted(PACKAGE.glob("*.py")) + sorted((ROOT / "tools").glob("*.py"))
    sources += [ROOT / s for s in ("train_transformer.py", "train_transformer_epochs.py")]
    for path in sources:
        code = path.read_text(encoding="utf-8")
        ast.parse(code, filename=str(path), feature_version=(3, 10))
        compile(code, str(path), "exec")
    expected = {name + ".spv" for p in SHADERS.glob("*.comp") for name, _ in variants(p)}
    binaries = {p.name for p in SHADERS.glob("*.spv")}
    require(expected and expected == binaries, f"Shader mismatch {sorted(expected ^ binaries)}")
    for name in binaries:
        data = (SHADERS / name).read_bytes()
        require(len(data) >= 20 and len(data) % 4 == 0 and
                struct.unpack_from("<I", data)[0] == 0x07230203, f"Bad SPIR-V header {name}")
    print(f"Python files {len(sources)}, SPIR-V headers {len(binaries)}")
    if options.wheel:
        with ZipFile(options.wheel) as wheel:
            require(wheel.testzip() is None, "Wheel CRC error")
            local = {p.relative_to(ROOT).as_posix() for p in PACKAGE.rglob("*")
                     if p.suffix in (".spv", ".comp", ".py")}
            bundled = {p for p in wheel.namelist() if p.startswith("iristensor/")}
            require(local == bundled, f"Wheel file mismatch {sorted(local ^ bundled)}")
            for name in local:
                require((ROOT / name).read_bytes() == wheel.read(name), f"Different bytes {name}")
            print(f"Wheel payload matches all {len(local)} source and shader files")


if __name__ == "__main__":
    main()
