"""Post hoc audit of unknown-symbol predictions on clean, written-word targets."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.hist10.analyze import write_csv
from .score import ROOT, configure, sha, stress


@torch.inference_mode()
def audit(hist10, hist11, hist12, masks, out):
    receipts = json.loads((ROOT / "results/correctness/targets.json").read_text())
    rows = []
    for corpus in stress.old.CORPORA:
        x, target, _, _ = stress.inputs(hist10, hist11, corpus)
        words = np.load(masks / f"{corpus}-words.npy", allow_pickle=False)
        if sha(words.tobytes()) != receipts[corpus]["word_mask_sha256"]:
            raise ValueError("Unexpected word mask")
        for seed in stress.old.SEEDS:
            for op in stress.OPS:
                model, _, digest, _ = stress.state(hist12,hist11,corpus,seed,op)
                pred = torch.cat([model(batch).argmax(-1) for batch in x.split(32)]).numpy()
                for subset, mask in (("words",words), ("known_words", words & (target.numpy()>3))):
                    rows.append(dict(corpus=corpus, seed=seed, operator=op, subset=subset,
                                     positions=int(mask.sum()), unknown_choices=int(((pred==1)&mask).sum()),
                                     checkpoint=digest))
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hist10", "hist11", "hist12", "masks", "out"):
        parser.add_argument(name, type=Path)
    args=parser.parse_args()
    configure(1)
    audit(args.hist10,args.hist11,args.hist12,args.masks,args.out)
