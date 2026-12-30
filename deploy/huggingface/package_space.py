"""Build an allowlisted, source-only Docker Space context from a committed tree."""

import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
UI = "apps/lastmile/"
FILES = ["LICENSE", "NOTICE", "DATA_LICENSES.md", "benchmarks/last_mile_synthetic.json"]
# Open map data for LASTMILE_BACKEND=fieldkit. Its own NOTICE.md travels with it.
MAP = "src/opentrace_ml/fieldkit/data/vadodara_demo/"
FILES.extend(
    UI + name
    for name in (
        "Map.tsx",
        "Lab.tsx",
        "Charts.tsx",
        "main.tsx",
        "api.ts",
        "plotly.d.ts",
        "style.css",
        "index.html",
        "package.json",
        "package-lock.json",
        "tsconfig.json",
        "requirements.txt",
        "adapter.py",
        "real_map.py",
        "server.py",
        "traces.py",
        "contract.py",
    )
)


def bundle(target: Path):
    target.mkdir(exist_ok=True, parents=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    names = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", sha, "src/opentrace_ml"], cwd=ROOT, text=True
    ).splitlines()
    files = FILES + [n for n in names if n.endswith(".py") or n.startswith(MAP)]
    archive = target / "opentrace-source.tar.gz"
    subprocess.run(
        ["git", "archive", "--format=tar.gz", "-o", str(archive.resolve()), sha, *files],
        cwd=ROOT,
        check=True,
    )
    with tarfile.open(archive) as tar:
        assert sorted(x.name for x in tar if x.isfile()) == sorted(files)
        assert all(x.isfile() or x.isdir() for x in tar)
    docker = (HERE / "Dockerfile").read_text()
    docker = "\n".join(
        "COPY --from=source /" + line[5:]
        if line.startswith("COPY ") and "--from=" not in line
        else line
        for line in docker.splitlines()
    )
    (target / "Dockerfile").write_text(
        f"# OpenTrace source {sha}\nFROM scratch AS source\nADD opentrace-source.tar.gz /\n\n{docker}\n"
    )
    shutil.copyfile(HERE / "README.md", target / "README.md")


if __name__ == "__main__":
    bundle(Path(sys.argv[1]))
