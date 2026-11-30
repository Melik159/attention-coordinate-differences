"""Rebuild one or all paired seeds at the archived validation-selected temperatures."""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from experiments.hist09.data import ROOT, canon, sha
from experiments.hist09.run import configure, hash_file
from experiments.hist11 import run as clean
from experiments.hist12 import control, stress


def run(work, h10, h11, seed, corpus):
    dataset = control.base.inputs(h10, corpus, True)
    receipt = json.loads((clean.RESULTS / f"{corpus}-test.json").read_text())
    with np.load(h11 / f"{corpus}-test.npz") as z:
        for key in ("test_x", "test_y"):
            if sha(z[key].tobytes()) != receipt[key]:
                raise ValueError("Held-out input differs from freeze")
            dataset[key] = torch.tensor(z[key], dtype=torch.long)
    choices = json.loads((clean.RESULTS / "selection.json").read_text())["winners"][corpus]
    centered = json.loads((control.RESULT / "center-selection.json").read_text())["winners"][corpus]
    sources = [hash_file(Path(mod.__file__)) for mod in (clean, control, control.base)]
    inputs = [hash_file(p) for p in (control.base.RESULT / f"{corpus}-freeze.json",
              clean.RESULTS / f"{corpus}-test.json", clean.RESULTS / "selection.json",
              control.RESULT / "center-selection.json")]
    for op, beta in choices.items():
        dest = control.base.path_for(h11, "confirm", corpus, "fresh", seed, op, beta)
        sig = sha(canon([sources, inputs, torch.__version__, corpus, op, beta, seed]))
        clean.fit(dest, dataset, op, beta, seed, True, sig)
    dest = control.directory(work, "confirm", corpus, seed, centered)
    sig = sha(canon([sources, inputs, torch.__version__, corpus, "center", centered, seed]))
    control.fit(dest, dataset, "confirm", corpus, seed, centered, sig)
    stress.evaluate(work, h11, corpus, seed, stress.inputs(h10, h11, corpus))
    archive = control.RESULT / "archives" / f"hist12-{corpus}-measurements.zip"
    with zipfile.ZipFile(archive) as z:
        for op in stress.OPS:
            member = f"stress/{corpus}/{seed}/{op}.npz"
            with z.open(member) as f, np.load(f) as expected, np.load(work / member) as actual:
                for key in expected.files:
                    np.testing.assert_allclose(actual[key], expected[key], atol=2e-5, rtol=1e-5)
    print(f"Verified all 4 operators against archived document arrays: {corpus} seed {seed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "build")
    parser.add_argument("--corpus", choices=clean.CORPORA, nargs="+", default=clean.CORPORA)
    parser.add_argument("--seeds", type=int, choices=clean.SEEDS, nargs="+", default=[41001])
    args = parser.parse_args()
    configure(1)
    for corpus in args.corpus:
        for seed in args.seeds:
            run(args.work / "hist12", args.work / "hist10", args.work / "hist11", seed, corpus)
