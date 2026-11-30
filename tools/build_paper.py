"""Draw the release figure and compile both editable preprints from the archived means."""
import csv
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/hist12/means.csv"
OPS = ("standard", "ye", "path", "center")
COLORS = ("#526272", "#89497c", "#006e66", "#a95112")
MARKERS = ("o", "s", "D", "^")


def render(lang):
    folder = ROOT / "paper" / lang
    with DATA.open() as stream:
        rows = {(r["corpus"], r["condition"], r["operator"]): r for r in csv.DictReader(stream)}
    french = lang == "fr"
    groups = ("clean", "slow_1.0", "scramble_1.0")
    ticks = ("Sans ajout", "Lisse", "Permutée") if french else ("Clean", "Smooth", "Shuffled")
    names = ("Standard", "Ye et al.", "Différences", "Centrage") if french else ("Standard", "Ye et al.", "Differences", "Centering")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75))
    for ax, corpus, title in zip(axes, ("tiny", "wiki"), ("TinyStories", "WikiText-2")):
        for off, op in enumerate(OPS):
            rs = [rows[corpus, condition, op] for condition in groups]
            means = [float(r["nll"]) for r in rs]
            errors = [[v - float(r["nll_lo95"]) for v, r in zip(means, rs)],
                      [float(r["nll_hi95"]) - v for v, r in zip(means, rs)]]
            ax.errorbar([x + (off-1.5)*.12 for x in range(3)], means, yerr=errors, fmt=MARKERS[off],
                        ms=4.5, capsize=2, lw=1, color=COLORS[off], label=names[off])
        ax.set_xticks(range(3), ticks, fontsize=9)
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(-.42, 2.42)
    axes[0].set_ylabel("NLL (nats / cible)" if french else "NLL (nats / target)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.subplots_adjust(bottom=.24, left=.09, right=.98, wspace=.3, top=.88)
    fig.savefig(folder / "robustness.pdf", metadata={"Author":"Mélik Lemariey","CreationDate":None})
    plt.close(fig)
    env = {**os.environ, "SOURCE_DATE_EPOCH":"1795996800"}
    with tempfile.TemporaryDirectory() as tmp:
        tex = folder / "preprint.tex"
        subprocess.run(["pandoc", "preprint.md", "-s", "-t", "latex", "--pdf-engine=xelatex",
                        "-V", "papersize:a4", "-V", "geometry:margin=22mm", "-V", "fontsize=11pt",
                        "-V", "mainfont=Latin Modern Roman", "-V", "colorlinks=true",
                        "-V", "urlcolor=teal", "-o", tex.name], cwd=folder, check=True, env=env)
        for _ in range(2):
            with (Path(tmp) / "compiler.out").open("w") as log:
                p=subprocess.run(["xelatex","-halt-on-error","-interaction=nonstopmode",
                                  "-output-directory="+tmp,tex.name], cwd=folder, env=env, stdout=log)
            if p.returncode:
                raise RuntimeError((Path(tmp)/"compiler.out").read_text()[-2200:])
        shutil.copyfile(Path(tmp) / "preprint.pdf", folder / "preprint.pdf")


if __name__ == "__main__":
    for language in ("fr", "en"):
        render(language)
