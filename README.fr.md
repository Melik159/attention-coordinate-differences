# Quand les différences entre coordonnées d’attention stabilisent-elles les prédictions ?

Recherche indépendante de Mélik Lemariey. Édition privée pour relecture du 30 novembre 2026. [Prépublication française](paper/fr/preprint.pdf) · [English preprint](paper/en/preprint.pdf) · [Brouillon LinkedIn français](publications/linkedin_fr.md) · [Texte LinkedIn à copier](publications/linkedin_fr.txt).

Sous une dérive lisse injectée dans les requêtes et les clés, le mécanisme de différences entre coordonnées obtient une perte de test plus basse que l’attention standard, l’opérateur de Ye et le centrage sur TinyStories et WikiText-2. Lorsque l’on permute les mêmes valeurs de perturbation, le centrage reprend l’avantage sur les deux corpus. Sur TinyStories intact, Ye obtient la meilleure moyenne. Un essai complémentaire en spectroscopie est documenté ci-dessous. La maintenance vibratoire reste à tester.

Un [complément sur le mot effectivement écrit](results/correctness/README.md) vérifie le premier choix. Sous dérive lisse unitaire, la différenciation retrouve 31,37 % des mots sur TinyStories et 0,28 % sur WikiText-2. Ye en retrouve respectivement 10,16 % et 1,17 %.

Les [trois tests complémentaires](results/followups/README.md) reproduisent le résultat sur de nouvelles histoires et documentent les limites sur WikiText-2 et sur des spectres Raman mesurés dans 15 laboratoires.

## Vérifier et réutiliser les résultats

Le [guide d’installation et d’exécution](README.md) donne les commandes complètes pour Python 3.12.11 sous Linux. Après installation, depuis la racine du dépôt, le recalcul hors ligne vérifie les deux archives de mesures puis exige une correspondance à l’octet près pour cinq fichiers.

~~~bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q experiments
python -m tools.replay
~~~

Pour repartir des deux corpus, les commandes suivantes vérifient les empreintes amont et reconstituent les partitions gelées. Le dernier appel entraîne les quatre mécanismes pour la première initialisation sur chacun des corpus, conserve les poids localement et compare les résultats par document aux archives.

~~~bash
mkdir -p build/hist11
python -m experiments.hist10.data build/corpus-cache build/hist10/data
python -m experiments.hist11.data build/corpus-cache build/hist11
python -m tools.refit --seeds 41001
~~~

Les chercheurs peuvent consulter les [observations par seed](results/hist12/individual.csv), les [intervalles appariés](results/hist12/contrasts.csv), les [trois décisions scientifiques](results/hist12/decision.json), les [traces historiques](evidence/README.md) et le [compte rendu de vérification](REPRODUCIBILITY.md). L’étude se limite à deux corpus, une petite architecture, deux réalisations de bruit et un ordre de coordonnées imposé. Les sources LaTeX et la figure sont jointes à chaque PDF.
