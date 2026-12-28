"""Collect outputs from fresh lab runs without changing or overwriting them."""
import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("inputs", nargs="+", metavar="[PREFIX=]DIR or NAME=FILE")
    args = parser.parse_args()
    plan = {}
    for spec in args.inputs:
        prefix, _, path = spec.partition("=") if "=" in spec else ("", "", spec)
        src = Path(path)
        if prefix and (Path(prefix).name != prefix or prefix == ".."):
            parser.error("use a file name or prefix without directory components")
        if src.is_dir():
            pairs = [(prefix + f.name, f) for f in sorted(src.iterdir())
                     if f.is_file() and f.suffix in {".json", ".jsonl", ".txt", ".npz"}]
        elif src.is_file():
            pairs = [(prefix or src.name, src)]
        else:
            parser.error(f"missing input {path}")
        if not pairs:
            parser.error(f"no supported outputs in {src}")
        for name, f in pairs:
            dest = args.target / name
            if dest in plan or dest.exists() or dest.is_symlink():
                parser.error(f"duplicate output {dest}")
            plan[dest] = f
    args.target.mkdir(parents=True, exist_ok=True)
    for dest, src in plan.items():
        with src.open("rb") as incoming, dest.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
        print(src, "->", dest)


if __name__ == "__main__":
    main()
