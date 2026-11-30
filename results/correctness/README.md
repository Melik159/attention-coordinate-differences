# Does the most likely word match the observed text?

Exploratory extension of the original intervention study. The [scoring protocol](../../experiments/correctness/PROTOCOL.md) defines exact lexical matches, reference populations, the five transitions and the uncertainty estimates. See the [coverage](targets.json), [integer counts by draw and seed](counts.csv), [means and conditional rates](summary.csv) and [paired differences](contrasts.csv). All CSV rates are proportions. Multiply by 100 for percentages or percentage-point differences.

The main population, `words`, includes all lowercased target tokens that contain a letter. The tokenizer preserves some contractions and alphanumeric expressions. Punctuation and pure numbers are excluded. Predicting the unknown symbol never earns credit for a written word. `known_words` restricts the denominator to words the model can emit. `tokens` follows the original ID-level task and credits an exact unknown-symbol match. Since a passage may have several plausible continuations, these measures evaluate agreement with this text.

The five integer cells describe two predictions at the same position before and after perturbation. `right_right` means both matched the original target, `right_wrong` counts answers lost, and `wrong_right` counts errors corrected. `same_wrong` and `different_wrong` separate unchanged errors from changes to another error. Draws share texts and are pooled within each seed. Reported intervals use 30 paired model initializations, conditional on these texts and two fixed perturbation draws.

## Reproduce

From the repository root, use the same CPython, PyTorch CPU, dependency versions and environment variables as in the [main instructions](../../README.md). To rebuild the tables offline from the published integer counts:

~~~bash
python -m experiments.correctness.analyze results/correctness/counts.csv build/correctness/replay
cmp build/correctness/replay/counts.csv results/correctness/counts.csv
cmp build/correctness/replay/summary.csv results/correctness/summary.csv
cmp build/correctness/replay/contrasts.csv results/correctness/contrasts.csv
~~~

To regenerate the counts from model outputs, first follow the main README to prepare the corpus inputs and refit all requested seeds (or restore the original frozen weights and their run receipts). Build the lexical mask from the pinned corpus shards and original vocabulary. The scorer verifies the target hashes, every checkpoint, the calibration RMS, and the flip count for each held-out document on each perturbed draw against the previous archive.

~~~bash
python -m experiments.correctness.targets build/corpus-cache build/correctness
python -m experiments.correctness.score build/hist10 build/hist11 build/hist12 build/correctness build/correctness/counts
python -m experiments.correctness.analyze build/correctness/counts build/correctness/recomputed
~~~

For a one-seed check, add `--seeds 41001` to the scorer. The per-seed CSVs may be compared with the corresponding rows in the released counts. The final analyzer requires the complete cohort. To distribute scoring, assign separate shards such as `--shard 0/2` and `--shard 1/2` writing to the same output directory.

A further diagnostic, chosen after seeing the low WikiText-2 lexical scores, counts clean first choices equal to the unknown symbol by seed. [Clean unknown choices](unknown_choices.csv). Regenerate it with the following command.

~~~bash
python -m experiments.correctness.unknown build/hist10 build/hist11 build/hist12 build/correctness build/correctness/unknown_choices.csv
~~~
