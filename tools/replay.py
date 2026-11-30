"""Regenerate every confirmatory number from per-document numerical observations."""
import argparse
import hashlib
import tempfile
from pathlib import Path
from zipfile import ZipFile

from experiments.hist09.data import ROOT
from experiments.hist12.analyze import analyze

FILES = ("individual.csv", "means.csv", "contrasts.csv", "components.csv", "decision.json")


def replay(output):
    reference = ROOT / "results/hist12"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for archive in sorted((reference / "archives").glob("*-measurements.zip")):
            with ZipFile(archive) as z:
                for name in z.namelist():
                    path = Path(name)
                    if path.is_absolute() or ".." in path.parts:
                        raise ValueError("Invalid archive member")
                    if path.parts[0] == "stress":
                        z.extract(name, work)
        analyze(work, output)
    for name in FILES:
        actual = (output / name).read_bytes()
        if actual != (reference / name).read_bytes():
            raise RuntimeError(f"Numerical replay differs in {name}")
        print(hashlib.sha256(actual).hexdigest(), name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "build/replay")
    replay(p.parse_args().output)
