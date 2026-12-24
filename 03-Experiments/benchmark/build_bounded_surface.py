"""Build the same CGAL evaluator with length-bounded geodesic search."""
from pathlib import Path
import argparse
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    base = root / "runtime/native-surface"
    source = (base / "evaluation.cpp").read_text()
    replacements = {
        "void calculate_mean_var": '#include "bounded_surface.h"\n\nvoid calculate_mean_var',
        "new void* [10]": "new void* [11]",
        "arg[9]=&disk_points;": "arg[9]=&disk_points;\n    arg[10]=&tree;",
        "NULL, calculate_density, arg": "NULL, calculate_bounded_density, arg",
        "#define THREAD 4": "#define THREAD 2",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError(f"Expected one occurrence of {old!r} in native evaluator")
        source = source.replace(old, new)
    target = base / "evaluation_bounded.cpp"
    target.write_text(source)
    includes = root / "runtime/cgal/usr/include"
    binary = base / ("evaluation_bounded.candidate" if args.candidate else "evaluation_bounded")
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-pthread", "-frounding-math", "-I", str(root),
         "-I", str(includes), "-I", str(includes / "x86_64-linux-gnu"), str(target),
         "-o", str(binary), "-l:libgmp.so.10", "-l:libmpfr.so.6"],
        check=True,
    )


if __name__ == "__main__":
    main()
