"""Offline lab replay. Run from embodied-ai/code with Python 3.12."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
# A chapter may share a lab with another chapter. B20 uses two.
CHAPTERS = {
    "A01": ["L01"],
    "A02": ["L01"],
    "A03": ["L01"],
    "A04": ["L02"],
    "A05": ["L03"],
    "A06": ["L03"],
    "A07": ["L04"],
    "A08": ["L05"],
    "A09": ["L05"],
    "A10": ["L06"],
    "B01": ["L07"],
    "B02": ["L07"],
    "B03": ["L07"],
    "B04": ["L08"],
    "B05": ["L08"],
    "B06": ["L09"],
    "B07": ["L10"],
    "B08": ["L10"],
    "B09": ["L11"],
    "B10": ["L11"],
    "B11": ["L12"],
    "B12": ["L12"],
    "B13": ["L13"],
    "B14": ["L14"],
    "B15": ["L15"],
    "B16": ["L16"],
    "B17": ["L15"],
    "B18": ["L17"],
    "B19": ["L18"],
    "B20": ["L16", "L19"],
    "B21": ["L19"],
    "C01": ["L20"],
    "C02": ["L21"],
    "C03": ["L22"],
    "C04": ["L23"],
    "C05": ["L24"],
    "C06": ["L25"],
    "C07": ["L26"],
    "C08": ["L27"],
    "C09": ["L28"],
    "C10": ["L29"],
    "C11": ["L30"],
    "C12": ["L31"],
    "C13": ["L32"],
    "C14": ["L33"],
    "C15": ["L34"],
    "D01": ["L35"],
    "D02": ["L36"],
    "D03": ["L37"],
    "D04": ["L38"],
    "D05": ["L39"],
    "D06": ["L40"],
    "D07": ["L41"],
    "D08": ["L42"],
    "D09": ["L43"],
    "D10": ["L44"],
    "D11": ["L45"],
    "D12": ["L46"],
    "D13": ["L47"],
    "D14": ["L48"],
    "D15": ["L49"],
    "E01": ["L50"],
    "E02": ["L51"],
    "E03": ["L52"],
    "E04": ["L53"],
    "E05": ["L54"],
    "E06": ["L55"],
    "E07": ["L56"],
    "E08": ["L57"],
    "E09": ["L58"],
    "F01": ["L59"],
    "F02": ["L60"],
    "F03": ["L61"],
    "F04": ["L62"],
    "F05": ["L63"],
    "F06": ["L64"],
    "F07": ["L65"],
    "F08": ["L66"],
    "F09": ["L67"],
    "F10": ["L68"],
}


def compare(a, b, key):
    if isinstance(a, (float, int)) and isinstance(b, (float, int)):
        assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-11), (key, a, b)
    elif isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            compare(x, y, f"{key}/{i}")
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), key
        for k in a:
            compare(a[k], b[k], f"{key}/{k}")
    else:
        assert a == b, (key, a, b)


def select():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("targets", nargs="*", help="分册、章节或实验编号，例如 B C04 L68。默认全部。")
    wanted = set()
    for tag in cli.parse_args().targets or list("ABCDEF"):
        tag = tag.upper()
        if tag in CHAPTERS:
            wanted.update(CHAPTERS[tag])
        elif len(tag) == 1 and tag in "ABCDEF":
            for chapter, groups in CHAPTERS.items():
                if chapter.startswith(tag):
                    wanted.update(groups)
        elif any(tag in groups for groups in CHAPTERS.values()):
            wanted.add(tag)
        else:
            cli.error(f"未知编号 {tag}")
    return sorted(wanted)


def main():
    if not __debug__:
        raise SystemExit("需要开启 Python 断言，请取消 -O 或 PYTHONOPTIMIZE")
    groups = select()
    tmp = ROOT / ".cache"
    tmp.mkdir(exist_ok=True)
    count = 0
    with TemporaryDirectory(dir=tmp) as scratch:
        work = Path(scratch)
        for folder in ["experiments", "results", "fixtures"]:
            shutil.copytree(ROOT / folder, work / folder, ignore=shutil.ignore_patterns("__pycache__"))
        env = dict(os.environ, HOME=scratch, TMPDIR=scratch, PYTHONPATH="", PYTHONOPTIMIZE="")
        for group in groups:
            number = int(group[1:])
            base = work / "experiments" / ("series" if number <= 19 else "advanced")
            before = count
            for script in sorted(base.glob(group + "_*.py")):
                source = script.read_text()
                if "--records" not in source and number > 6:
                    continue
                flags = ["--records"] if "--records" in source else []
                for extra in ([[], ["--extended"]] if "--extended" in source else [[]]):
                    cmd = [sys.executable, "-B", "-S", str(script), *flags, *extra]
                    proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
                    if proc.returncode:
                        raise SystemExit(f"{script.name}\n{proc.stdout[-500:]}\n{proc.stderr[-2000:]}")
                    print("OK", script.stem, *flags, *extra, flush=True)
                    count += 1
            assert count > before, group
            if number <= 6:
                record = f"results/series/{group}.json"
                compare(json.loads((work / record).read_text()), json.loads((ROOT / record).read_text()), group)
    print(f"完成 {len(groups)} 组实验，{count} 次复核。未重新采集设备计时。")


if __name__ == "__main__":
    main()
