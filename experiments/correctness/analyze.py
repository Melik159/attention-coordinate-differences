"""Calculate exact-match rates, conditional transitions and paired seed intervals."""
import argparse
from collections import defaultdict
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from experiments.hist10.analyze import write_csv
from experiments.hist11.analyze import interval
from .score import CONDITIONS, OUTCOMES, ROOT, SUBSETS, stress

RESULT = ROOT / "results/correctness"


def read_counts(paths):
    counts = {}
    for path in paths:
        with path.open() as stream:
            for r in csv.DictReader(stream):
                key = (r["corpus"], int(r["seed"]), r["operator"], r["condition"], int(r["draw"]), r["subset"])
                x = np.array([int(r[k]) for k in OUTCOMES])
                if key in counts or min(x) < 0:
                    raise ValueError(f"Duplicate or invalid counts in {key}")
                counts[key] = x
    return counts


def rates(x):
    kept, lost, fixed, same_wrong, other_wrong = x
    n = x.sum()
    def fraction(a, b):
        return a/b if b else np.nan
    return dict(accuracy=(kept+fixed)/n, clean_accuracy=(kept+lost)/n,
                kept_share=kept/n, lost_share=lost/n, fixed_share=fixed/n,
                same_wrong_share=same_wrong/n, different_wrong_share=other_wrong/n,
                retain_if_correct=fraction(kept, kept+lost),
                correct_if_unchanged=fraction(kept, kept+same_wrong),
                fix_if_wrong=fraction(fixed, fixed+same_wrong+other_wrong))


def analyze(paths, out):
    data = read_counts(paths)
    target = json.loads((RESULT / "targets.json").read_text())
    with (stress.RESULT / "individual.csv").open() as f:
        flips = {(r["corpus"], int(r["seed"]), r["operator"], r["condition"]):float(r["flip_fraction"])
                 for r in csv.DictReader(f)}
    expected = set()
    seed_rates = defaultdict(list)
    rows = []
    for corpus, seed, op, condition in itertools.product(stress.old.CORPORA, stress.old.SEEDS, stress.OPS, CONDITIONS):
        draws = range(1 if condition == "clean" else stress.DRAWS)
        for subset in SUBSETS:
            cells = []
            for draw in draws:
                key = (corpus, seed, op, condition, draw, subset)
                x = data[key]
                clean = data[corpus, seed, op, "clean", 0, subset]
                if x.sum() != target[corpus][subset] or x[0]+x[1] != clean[0]:
                    raise ValueError(f"Inconsistent target denominator or clean correctness for {key}")
                if condition == "clean" and x[1]+x[2]+x[4] != 0:
                    raise ValueError(f"A clean prediction changed for {key}")
                if subset == "words" and not np.array_equal(x[:3], data[(*key[:-1],"known_words")][:3]):
                    raise ValueError(f"Unknown word was credited in {key}")
                expected.add(key)
                cells.append(x)
                rows.append(dict(corpus=corpus, seed=seed, operator=op, condition=condition, draw=draw,
                                 subset=subset, **dict(zip(OUTCOMES,x,strict=True))))
            total = np.sum(cells, axis=0)
            if subset == "tokens":
                flip = total[[1,2,4]].sum()/total.sum()
                if abs(flip-flips[corpus,seed,op,condition]) > 1e-12:
                    raise ValueError("Archived all-token flip rate mismatch")
            for metric, rate in rates(total).items():
                seed_rates[corpus, condition, op, subset, metric].append(rate)
    if expected != data.keys():
        raise ValueError("Unexpected experiment rows")
    summary, contrasts = [], []
    for (corpus, condition, op, subset, metric), values in seed_rates.items():
        vec = np.asarray(values)
        defined = vec[np.isfinite(vec)]
        mu, sd, lo, hi = interval(defined) if len(defined)>1 else (None,)*4
        summary.append(dict(corpus=corpus, condition=condition, operator=op, subset=subset, metric=metric,
                            seeds_defined=len(defined), mean=mu, seed_sd=sd, low95=lo, high95=hi))
        if op == "path" or metric != "accuracy":
            continue
        delta = np.array(seed_rates[corpus,condition,"path",subset,metric])-vec
        mu,sd,lo,hi = interval(delta)
        contrasts.append(dict(corpus=corpus,condition=condition,subset=subset,comparator=op,
                              path_minus_comparator=mu,seed_sd=sd,low95=lo,high95=hi))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"counts.csv",rows)
    write_csv(out/"summary.csv",summary)
    write_csv(out/"contrasts.csv",contrasts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="Counts CSV or a directory of per-seed CSVs")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    paths = sorted(args.input.glob("*.csv")) if args.input.is_dir() else [args.input]
    analyze(paths, args.output)
