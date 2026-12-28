"""Build Vulkan 1.0 shaders with the optional Vulkan SDK.

Run without flags to rebuild all kernels, or --mm-only to rebuild GEMM only.
mm_r4.comp is compiled twice per orientation, producing 4x4 and 8x4 tiles.
mm_xe.comp specializes both 16-deep and 32-deep panels for each orientation.
The numeric suffix is trans_a | (trans_b << 1). No reduced-precision types.
"""
from pathlib import Path
import argparse
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1] / "iristensor" / "shaders"


def variants(src):
    if src.stem == "mm_r4":
        for wide in (0, 1):
            for flag in range(4):
                yield f"mm_r{8 if wide else 4}_{flag}", [f"-DTRANS={flag}", f"-DWIDE={wide}"]
    elif src.stem == "mm_xe":
        for panel in (16, 32):
            for flag in range(4):
                yield f"mm_xe{panel}_{flag}", [f"-DTRANS={flag}", f"-DPANEL={panel}"]
    elif src.stem in ("mm_s4", "mm_r88"):
        for flag in range(4):
            yield f"{src.stem}_{flag}", [f"-DTRANS={flag}"]
    else:
        yield src.stem, []
        if src.stem in ("vkt_embed", "vkt_loss", "vkt_index", "vkn_adamw", "vkn_adamw4"):
            yield src.stem + "_replay", ["-DREPLAY=1"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mm-only", action="store_true", help="Only rebuild the GEMM family")
    args = parser.parse_args()
    files = sorted(ROOT.glob("mm*.comp" if args.mm_only else "*.comp"))
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        built = []
        for src in files:
            for name, defines in variants(src):
                dest = Path(temp) / (name + ".spv")
                opts = ["-Os"] if src.stem.startswith("mm") else []
                subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.0",
                                *opts, *defines, str(src), "-o", str(dest)], check=True)
                subprocess.run(["spirv-val", "--target-env", "vulkan1.0", str(dest)], check=True)
                built.append(dest)
        # Leave previous binaries intact on any compile or validation failure.
        for dest in built:
            dest.replace(ROOT / dest.name)
        print(f"Built and validated {len(built)} shader(s).")


if __name__ == "__main__":
    main()
