"""Score exact-word top-1 correctness on the frozen HIST-12 interventions."""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from experiments.hist09.data import ROOT, sha
from experiments.hist09.run import configure
from experiments.hist12 import stress
from experiments.hist12.analyze import CONDITIONS

SUBSETS = ("tokens", "words", "known_words")
OUTCOMES = ("right_right", "right_wrong", "wrong_right", "same_wrong", "different_wrong")


def transition_counts(before, after, target, words):
    """Five disjoint counts in each target population, with explicit unknown handling."""
    first = before == target
    second = after == target
    changed = before != after
    known = target > 3
    totals = []
    for name in SUBSETS:
        eligible = np.ones(target.shape, dtype=bool) if name == "tokens" else words
        if name == "known_words":
            eligible = eligible & known
        can_match = known if name != "tokens" else True
        a, b = first & can_match, second & can_match
        both_wrong = ~a & ~b
        cells = (a & b, a & ~b, ~a & b, both_wrong & ~changed, both_wrong & changed)
        totals.append([np.count_nonzero(eligible & cell) for cell in cells])
    return np.array(totals, dtype=np.int64)


def predictions(model, op, beta, ids, noise, sl, qr, kr, basis):
    valid = ids != 0
    q, k, v = stress.project(model, ids)
    for draw, (sign, iso, erase) in enumerate(noise):
        masked_ids = ids.masked_fill((ids > 3) & erase[sl], 1)
        yield "erase", draw, model(masked_ids).argmax(-1).numpy()
        for profile in stress.PROFILES:
            u = sign[:, sl] * (iso[:, sl] if profile == "isotropic" else basis[profile])
            for a in stress.AMPLITUDES:
                logits = stress.predict(model, op, beta, q + a*qr*u[0], k + a*kr*u[1], v, valid)
                yield f"{profile}_{a}", draw, logits.argmax(-1).numpy()


@torch.inference_mode()
def score_seed(hist11, hist12, task, seed, data, words, archive, out):
    x, y, val, noise = data
    standard, _, _, _ = stress.state(hist12, hist11, task, seed, "standard")
    qr, kr = stress.validation_rms(standard, val)
    basis = stress.profiles()
    rows = []
    for op in stress.OPS:
        model, beta, digest, _ = stress.state(hist12, hist11, task, seed, op)
        member = f"stress/{task}/{seed}/{op}"
        meta = json.loads(archive.read(member + ".json"))
        raw = archive.read(member + ".npz")
        if digest != meta["checkpoint"] or sha(raw) != meta["raw"]:
            raise ValueError("Archived model or observation identity mismatch")
        np.testing.assert_array_equal(qr.flatten().numpy(), meta["query_rms"])
        np.testing.assert_array_equal(kr.flatten().numpy(), meta["key_rms"])
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            flips = {name: z[name][:, :, 1] * y.shape[1] for name in CONDITIONS}
        totals = {name: np.zeros((len(flips[name]), len(SUBSETS), len(OUTCOMES)), dtype=np.int64)
                  for name in CONDITIONS}
        for start in range(0, len(x), 32):
            sl = slice(start, start+32)
            ids, target = x[sl], y[sl].numpy()
            before = model(ids).argmax(-1).numpy()
            totals["clean"][0] += transition_counts(before, before, target, words[sl])
            for name, draw, after in predictions(model, op, beta, ids, noise, sl, qr, kr, basis):
                changed = np.count_nonzero(before != after, axis=1)
                if not np.array_equal(changed, flips[name][draw, sl]):
                    raise ValueError(f"Document flip mismatch in {task}/{seed}/{op}/{name}/{draw}")
                totals[name][draw] += transition_counts(before, after, target, words[sl])
        for name in CONDITIONS:
            for draw, counts in enumerate(totals[name]):
                for subset, cells in zip(SUBSETS, counts, strict=True):
                    rows.append(dict(corpus=task, seed=seed, operator=op, condition=name, draw=draw,
                                     subset=subset, **dict(zip(OUTCOMES, cells, strict=True))))
    dest = out / f"{task}-{seed}.csv"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hist10", "hist11", "hist12", "masks", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, choices=stress.old.SEEDS, default=stress.old.SEEDS)
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    shard, n = map(int, args.shard.split("/"))
    if not 0 <= shard < n:
        parser.error("Shard must be zero-based i/n")
    configure(1)
    args.out.mkdir(exist_ok=True, parents=True)
    receipt = json.loads((ROOT / "results/correctness/targets.json").read_text())
    for corpus in stress.old.CORPORA:
        data = stress.inputs(args.hist10, args.hist11, corpus)
        words = np.load(args.masks / f"{corpus}-words.npy", allow_pickle=False)
        if words.shape != data[1].shape or sha(words.tobytes()) != receipt[corpus]["word_mask_sha256"]:
            raise ValueError("Word mask differs from the verified corpus reconstruction")
        archive_path = stress.RESULT / "archives" / f"hist12-{corpus}-measurements.zip"
        with ZipFile(archive_path) as archive:
            for seed in args.seeds[shard::n]:
                score_seed(args.hist11, args.hist12, corpus, seed, data, words, archive, args.out)
                print(corpus, seed, flush=True)
