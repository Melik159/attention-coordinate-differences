# When do differences between attention coordinates stabilize predictions?

Independent research by Mélik Lemariey. Private review edition, 30 November 2026. [Guide français](README.fr.md) · [English preprint](paper/en/preprint.pdf) · [Prépublication française](paper/fr/preprint.pdf) · [LinkedIn drafts](publications/) · [Copy-ready LinkedIn text](publications/linkedin_en.txt).

Under a smooth disturbance injected into frozen query and key vectors, adjacent-coordinate differences improved held-out loss relative to standard attention, the Ye two-map operator and a trained centered dot product. Shuffling the very same entries reversed the comparison with centering on both corpora. Ye had the lowest mean clean TinyStories loss. The experiment tests selective robustness in a small language model. Its applicability to natural disturbances and ordered sensor data remains open.

| Absolute test loss at unit smooth drift (lower is better) | Standard | Ye | Adjacent differences | Centered |
|---|---:|---:|---:|---:|
| TinyStories | 4.45685 | 5.94947 | 3.05171 | 4.58108 |
| WikiText-2 | 3.86040 | 3.87620 | 3.65456 | 3.75194 |

Read the [prospective intervention protocol](experiments/hist12/PROTOCOL.md), [clean comparison protocol](experiments/hist11/PROTOCOL.md), [all means](results/hist12/means.csv), [paired intervals](results/hist12/contrasts.csv), [every seed](results/hist12/individual.csv), and [decisions, including the failed missing-context claim](results/hist12/decision.json). Historical evidence follows the [archive chronology](evidence/README.md).

A later [exact-word follow-up](results/correctness/README.md) measures whether the first choice equals the word in the text. Under unit smooth drift, differencing finds 31.37% of TinyStories words and 0.28% of WikiText-2 words. Ye finds 10.16% and 1.17%, respectively.

The [three follow-up tests](results/followups/README.md) replicated the TinyStories effect on new stories, tested whole-word subword generation on WikiText-2, and evaluated real Raman spectra from 15 laboratories.

## Offline statistical replay

Use CPython 3.12.11 on Linux. These commands install the CPU reference stack. After dependency installation, unit tests and the statistical replay need no network, corpus or checkpoints. Run from the repository root. Required disk for raw measurements is under 40 MB compressed.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
pip install -r requirements.txt
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q experiments
python -m tools.replay
~~~

The replay verifies observation hashes, aggregates draws within documents and seeds, and requires byte-for-byte agreement with five result tables/decision files. The two archives store numerical arrays, experiment receipts and hashes. A row in the intervention arrays is a document, not an independent training replicate. The seed is the unit of inference.

## Refit from corpus sources

The data commands fetch only the specified upstream shards, verify their SHA-256s, exclude previously used windows and enforce the archived partition hashes. The fitted temperatures and selection scores are included. Use the same environment variables as for the replay.

~~~bash
mkdir -p build/hist11
python -m experiments.hist10.data build/corpus-cache build/hist10/data
python -m experiments.hist11.data build/corpus-cache build/hist11
python -m tools.refit --seeds 41001
~~~

This refits standard, Ye, path and centered attention on both corpora, saves local checkpoints, runs all 12 intervention conditions, and compares every per-document array against the archive (absolute tolerance 0.00002, relative tolerance 0.00001). Use separate work directories for concurrent trainers. Completed fits are reused on rerun. To refit the full 240-model cohort with Bash, run the following after preparing the corpora.

~~~bash
python -m tools.refit --seeds {41001..41030}
~~~

The core operators are in [model.py](experiments/hist09/model.py), [clean comparator](experiments/hist11/run.py) and [centered control](experiments/hist12/control.py). [stress.py](experiments/hist12/stress.py) defines the perturbation basis, calibration, and prediction measurements. The upstream parity check can be rerun with `python -m experiments.hist11.reference build/upstream`. It verifies the hashes of the two reference files from Microsoft's public implementation before using them.

## Editable publication files

The two preprints include editable Markdown and standalone LaTeX in each language directory. Use `xelatex preprint.tex` twice inside that directory to rebuild the local PDF with the adjacent figure. To rebuild both figures and both papers from the archived CSV, install Pandoc, XeLaTeX with English/French Babel support and Latin Modern fonts, and Matplotlib (release build 3.11.2), then run `python -m tools.build_paper` from the root. [Review and reproduction record](REPRODUCIBILITY.md).

## Corpus terms and attribution

Source revisions, files and their hashes are in the [corpus manifest](configs/historical_revalidation/sources.json). Original corpus text and model checkpoints are kept outside this edition. TinyStories is licensed under CDLA-Sharing-1.0 according to its pinned dataset card. The WikiText card lists CC BY-SA 3.0 and GFDL. Consult the upstream notices for reuse of their text. [TinyStories card](https://huggingface.co/datasets/roneneldan/TinyStories/blob/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/README.md) · [WikiText card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md).

Original release software uses Apache-2.0. No dependency is vendored. The research environment installs PyTorch, NumPy and SciPy (BSD-family), PyArrow (Apache-2.0), psutil (BSD-3-Clause), and pytest (MIT). [License](LICENSE) · [Notice](NOTICE).
