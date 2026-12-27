"""Check an installed wheel and packed npm library together outside the checkout.

Run in an isolated environment containing the wheel, test requirements and
desired extras. See RELEASING.md for the package build and verification order.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import chronofy

ROOT = Path(__file__).resolve().parents[1]


def verify_python(wheel: Path) -> None:
    package = Path(chronofy.__file__).resolve().parent
    if package.is_relative_to(ROOT / "chronofy"):
        raise RuntimeError("The source checkout is shadowing the installed wheel")
    with zipfile.ZipFile(wheel) as archive:
        files = {p for p in archive.namelist() if p.startswith("chronofy/") and p.endswith(".py")}
        installed = {p.relative_to(package.parent).as_posix() for p in package.rglob("*.py")}
        if files != installed:
            raise RuntimeError("Installed Python files differ from wheel manifest")
        for name in files:
            if (package.parent / name).read_bytes() != archive.read(name):
                raise RuntimeError(f"Installed module differs from wheel: {name}")
    print(f"Verified {len(files)} installed Python modules from {wheel.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("tarball", type=Path)
    args = parser.parse_args()
    verify_python(args.wheel)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    with tempfile.TemporaryDirectory(prefix="chronofy-") as tmp:
        work = Path(tmp)

        def run(*command: str) -> None:
            subprocess.run(command, cwd=work, env=env, check=True)

        # Only examples, tests and their inputs travel to the clean directory.
        shutil.copyfile(ROOT / "README.md", work / "README.md")
        for name in ("tests", "examples/temporal", "docs/temporal"):
            shutil.copytree(ROOT / name, work / name, ignore=shutil.ignore_patterns("__pycache__"))
        runners = work / "npm/test"
        runners.mkdir(parents=True)
        for name in ("vectors.json", "compare.cjs", "compare_learned.cjs", "compare_hazard.cjs"):
            shutil.copyfile(ROOT / "npm/test" / name, runners / name)
        run(
            "npm",
            "install",
            "--offline",
            "--no-audit",
            "--no-fund",
            "--ignore-scripts",
            "--no-save",
            str(args.tarball.resolve()),
        )
        # The runners use require(".."). Resolve that entry to the packed library.
        (work / "npm/index.js").write_text(
            'module.exports = require("chronofy");\n', encoding="utf-8"
        )
        run(
            "node",
            "-e",
            "require('node:assert/strict').equal(require.resolve('chronofy'),"
            "require('node:path').resolve('node_modules/chronofy/index.js'))",
        )
        run(sys.executable, "-I", "-m", "pytest", "-q", "tests")
        for example in sorted((work / "examples/temporal").glob("*.py")):
            run(sys.executable, "-I", "-W", "error", str(example))
        for module in ("compare", "compare_learned", "compare_hazard"):
            run(sys.executable, "-m", f"tests.temporal.{module}")


if __name__ == "__main__":
    main()
