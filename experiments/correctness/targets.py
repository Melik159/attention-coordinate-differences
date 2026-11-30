"""Reconstruct lexical target masks from the frozen original corpus rows."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiments.hist09.data import canon, sha
from experiments.hist11.run import CORPORA, ROOT
from experiments.historical_revalidation import data as source


def build(corpus, raw, out):
    train = json.loads((ROOT / f"results/hist10/{corpus}-freeze.json").read_text())
    test = json.loads((ROOT / f"results/hist11/{corpus}-test.json").read_text())
    if source.acquire(raw, corpus) != test["sources"]:
        raise ValueError("Corpus revisions differ")
    membership = train["splits"]["train"]["ids"][:512]
    requested = set(membership + test["ids"])
    texts = {uid: source.tokenize(text)[:32]
             for group in source.official(raw, corpus).values() for uid, text, _ in group
             if uid in requested}
    frequency = Counter(w for uid in membership for w in texts[uid])
    words = sorted(frequency, key=lambda w: (-frequency[w], w))[:1020]
    if sha(canon(words)) != test["vocab_sha256"]:
        raise ValueError("Vocabulary differs from freeze")
    vocab = {w: i + 4 for i, w in enumerate(words)}
    rows = [texts[uid] for uid in test["ids"]]
    y = np.array([[vocab.get(w, 1) for w in row] for row in rows], dtype=np.int32)
    if sha(y.tobytes()) != test["test_y"]:
        raise ValueError("Reconstructed targets differ from freeze")
    mask = np.array([[any(ch.isalpha() for ch in w) for w in row] for row in rows], dtype=bool)
    np.save(out / f"{corpus}-words.npy", mask)
    return dict(rows=len(y), tokens=y.size, words=int(mask.sum()), known_words=int((mask & (y > 3)).sum()),
                unknown_tokens=int((y == 1).sum()), word_mask_sha256=sha(mask.tobytes()),
                target_sha256=test["test_y"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = {c: build(c, args.raw, args.out) for c in CORPORA}
    (args.out / "targets.json").write_text(json.dumps(result, indent=2) + "\n")
