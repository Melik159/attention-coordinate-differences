# Trois essais de validation · Three follow-up tests

Private review by Mélik Lemariey. Les règles de sélection, les comparateurs et les décisions ont été consignés avant le calcul des scores dans le [protocole](../../experiments/followups/PROTOCOL.md). Les trois essais numériques ont été exécutés sur CPU. Chaque ligne ci-dessous a son propre critère de réussite.

| Essai | Mesure principale | Standard | Ye | Différences | Autre témoin | Décision |
|---|---|---:|---:|---:|---:|---|
| T1 · 512 nouvelles histoires | Mot exact sous dérive lisse | 16,64 % | 10,28 % | **31,67 %** | Centrage 15,97 % | Réplication réussie |
| T2 · WikiText-2, vocabulaire en sous-mots | Mot entier exact sous dérive lisse | 4,01 % | 5,89 % | **5,52 %** | Centrage 4,69 % | Supériorité sur les trois témoins non confirmée |
| T3 · SERS, fort changement de fond | Sensibilité à 5 % de fausses alertes, interpolation ROC | 86,11 % | — | **73,96 %** | Aire du pic après correction du fond 86,31 % | Bénéfice applicatif non confirmé |

**T1.** Les mêmes 120 modèles TinyStories sont évalués sur 14 469 nouvelles positions de mots, quatre nouveaux tirages partagés et quatre conditions. La différenciation passe de 31,87 % de réponses justes sans perturbation à 31,67 % sous dérive lisse unitaire. Elle conserve 97,37 % de ses mots initialement justes. La permutation des mêmes valeurs de dérive ramène l’exactitude à 12,28 %. L’avantage sur le standard est de 15,03 points. Sa borne inférieure simultanée est de 14,09 points, avec rééchantillonnage apparié des histoires et des initialisations. L’indépendance porte sur les passages et tirages de bruit. Les modèles ont été réutilisés. [Partitions](tiny-freeze.json) · [Décisions](language-decisions.json).

**T2.** Chaque modèle peut produire les mots normalisés à partir de morceaux de vocabulaire. Nous avons effectué 24 entraînements pilotes puis 40 entraînements appariés sur dix initialisations. Un mot n’est compté juste qu’une fois sa fin effectivement prédite. Sur 2 028 mots de 507 passages, l’écart avec Ye est de −0,37 point, IC apparié à 95 % [−1,07 ; +0,32]. Aucun des quatre mécanismes n’a retrouvé sous dérive lisse un seul des 810 mots qui étaient hors de l’ancien vocabulaire. Tous ces mots pouvaient pourtant être encodés et décodés sans symbole inconnu. La sélection des positions et l’unité d’entraînement changent par rapport au test historique ; comparer directement les pourcentages des deux campagnes ne permet pas d’isoler un effet causal du tokenizer. [Températures et pilotes](wiki-selection.json) · [Validation et paramètres](wiki-fits.json) · [Résultats individuels](language-seeds.csv).

**T3.** Nous avons téléchargé le fichier original de Fornasaro et al., qui contient 3 516 spectres SERS, dont 234 blancs, enregistrés dans 15 laboratoires. Les deux plus faibles concentrations positives par méthode définissent les cas de faible concentration. Les répliques techniques sont regroupées avant comparaison des lots. Chaque laboratoire de test est exclu de l’apprentissage des gabarits. Sur les lots dont le fond varie le plus, 12 laboratoires fournissent à la fois des positifs et des blancs (64 observations positives et 43 blancs). À seuil calibré sur les autres laboratoires, les sensibilités effectivement obtenues sont de 71,18 % pour les différences, 75,35 % pour le standard et 77,43 % pour l’aire corrigée. Les taux de fausses alertes correspondants sont 3,47 %, 3,47 % et 5,56 %. Ces nombres et le tableau ROC répondent à deux questions distinctes. Le banc applique l’opérateur à des canaux spectraux ordonnés et à deux gabarits mesurés. L’identité des préparations et les changements de fond sont documentés. Les données ne séparent pas les effets de lot, de substrat et de temps et ne constituent pas une série horodatée sur une cuve inchangée. [Détail par laboratoire](spectral-folds.csv) · [Scores tenus à l’écart](spectral-scores.csv) · [Données originales, CC BY 4.0](https://doi.org/10.5281/zenodo.3572359) · [Article source](https://doi.org/10.1021/acs.analchem.9b05658).

## English reading guide

On new TinyStories, the predeclared advantage under the imposed smooth query/key drift replicated against all three comparators. On WikiText-2, greedy whole-word decoding with a shared lossless subword vocabulary did not establish the required lead over all baselines. On real Raman measurements from held-out laboratories, a conventional baseline-corrected peak integral and ordinary template dot products both had higher mean sensitivity than adjacent differences at the specified false-positive rate. The measurement pairs span sample batches, so this experiment cannot isolate a purely temporal instrument drift. The [operator means](language-means.csv), [paired statistical decisions](language-decisions.json) and [spectral decision](spectroscopy.json) retain all specified conditions, including the unfavorable results.

## Reproduce

Use the Linux CPU environment from the [root README](../../README.md), including the pinned tokenizers version. The source data modules verify SHA-256 before use. The first two commands below replay the language summaries from compact anonymous observations and independently retrieve the 10 MB SERS CSV from Zenodo to evaluate the spectroscopy benchmark.

~~~bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m experiments.followups.analyze build/followups/replay --archive results/followups/language-observations.npz
python -m experiments.followups.spectra build/followups/spectra build/followups/replay
~~~

For end-to-end refitting, let the HIST-10/11/12 directories contain the verified data and frozen models described in the root README. The prior refit command with seeds 41001 through 41030 supplies them. The raw cache must contain the pinned TinyStories/WikiText shards or be writable for downloading. All other outputs stay under the designated work directory.

~~~bash
work=build/followups
raw=build/corpus-cache
python -m experiments.followups.stories prepare "$work/tiny" "$raw" build/hist10 build/hist11 build/hist12
python -m experiments.followups.stories score "$work/tiny" "$raw" build/hist10 build/hist11 build/hist12
python -m experiments.followups.wiki prepare "$work/wiki" --raw "$raw"
python -m experiments.followups.wiki pilot "$work/wiki"
python -m experiments.followups.wiki select "$work/wiki"
python -m experiments.followups.wiki confirm "$work/wiki"
python -m experiments.followups.word_decode "$work/wiki"
python -m experiments.followups.analyze "$work/recomputed" --pack "$work"
~~~

The scoring/training commands support disjoint zero-based `--shard I --shards N`. All table rates are proportions. The anonymous numeric language archive stores TinyStories correct/retained counts summed over four draws by seed, operator, condition and story, and WikiText whole-word correctness by seed, operator, condition, draw and case. WikiText clean results are duplicated along the draw axis for shape consistency. The primary paired intervals on WikiText condition on the fixed rows. The 5% ROC operating point is interpolated because some test labs have only a few blanks. All spectra and metadata come from the original [Zenodo record](https://zenodo.org/records/3572359). The retrieval code selects `ILSdata.csv`, identified in [spectroscopy.json](spectroscopy.json) by its SHA-256. The original authors retain attribution.

The original BPE trainer was fitted exclusively on the WikiText training rows plus a fixed base alphabet. A fresh training process reproduced all merge rules during release QA but assigned some tied terminal characters different integer IDs. For exact reproduction, the default data-preparation command now loads the [actual trained tokenizer](../../configs/followups/wiki-tokenizer.json) and checks its SHA-256 and every encoded array against the original freeze. The optional `--train-tokenizer` switch exercises the training recipe in a separate work directory. The learned piece vocabulary derives from [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext), whose original notices list CC BY-SA 3.0 and GFDL.

### Essai de dérive temporelle sur une même cuve

Pour isoler cette question encore ouverte, conserver le même échantillon scellé pendant la série, horodater les acquisitions, alterner blancs et faibles concentrations préparées à l’aveugle et mesurer une référence stable à chaque passage. Répartir des séries entières entre calibration et test, y compris une journée ou un appareil tenu à l’écart. Fixer les seuils sur les blancs de calibration, puis publier sensibilité et fausses alertes réellement observées sur les séries de test, avec incertitude par série. La série interlaboratoires présente ici ne fournit pas cette identification temporelle. Le [manifeste de provenance](source.json) identifie le CSV utilisé et l’archive originale téléchargée.
