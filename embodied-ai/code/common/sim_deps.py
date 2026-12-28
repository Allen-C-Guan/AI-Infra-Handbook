"""Local extraction only. Ubuntu jammy/arm64. Uses existing signed apt package indexes."""

import concurrent.futures
import hashlib
import re
import subprocess
import urllib.request
from pathlib import Path

packages = ["libosmesa6", "libgl1", "libegl1"]
listing = subprocess.check_output(
    ["apt-get", "-s", "--no-install-recommends", "install", *packages], text=True
)
names = re.findall("^Inst ([^ ]+) ", listing, flags=re.M)
data = subprocess.check_output(["apt-cache", "show", *names], text=True)
pool = {}
for block in data.split("\n\n"):
    d = dict(re.findall(r"^(\S+): (.*)", block, flags=re.M))
    if "Filename" in d:
        pool.setdefault(d["Package"], []).append(d)


def load(items):
    for a in items:
        f = Path(".cache") / Path(a["Filename"]).name
        for root in (
            "https://ports.ubuntu.com/ubuntu-ports/",
            "https://mirrors.huaweicloud.com/ubuntu-ports/",
        ):
            try:
                if not f.exists():
                    f.write_bytes(
                        urllib.request.urlopen(root + a["Filename"], timeout=25).read()
                    )
                if hashlib.sha256(f.read_bytes()).hexdigest() != a["SHA256"]:
                    f.unlink()
                    continue
                subprocess.run(["dpkg-deb", "-x", f, ".envs/simlibs"], check=True)
                return
            except Exception as e:
                print(a["Package"], e)
    print("FAILED", items[0]["Package"])


with concurrent.futures.ThreadPoolExecutor(10) as ex:
    list(ex.map(load, pool.values()))
