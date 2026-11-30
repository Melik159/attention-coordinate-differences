# Quand un modèle de langage garde-t-il son premier choix ?

*Mélik Lemariey*

En décembre 2023, j’ai commencé à étudier l’attention des Transformers en observant les écarts entre les représentations de deux mots ou fragments de mots successifs. Dans les petits modèles de langage que j’ai testés, mon mécanisme aide à garder la même prédiction quand des coordonnées voisines subissent presque le même décalage.

Le 2 janvier 2024, j’ai intégré dans un prototype une forme discrète de la règle du produit de Leibniz pour décrire comment varie le produit de deux quantités. Le lendemain, j’ai essayé une autre idée. Pour comparer deux suites de nombres, je regarde où elles montent et descendent ensemble. Si l’une passe de « 2, 5, 4 » à « 12, 15, 14 », elle monte toujours de 3 puis descend de 1. Ce sont ces écarts que mon mécanisme utilise pour calculer l’attention. J’ai écarté les scores de mes premiers prototypes après avoir découvert que les modèles sauvegardés n’exécutaient pas ce calcul.

**Que signifient les résultats ?** Imaginez qu’après « Elle ouvre la… », un modèle propose « porte ». On garde la phrase et on perturbe uniquement les nombres à l’intérieur du modèle. Propose-t-il encore « porte » ? Sur TinyStories, avec la plus forte dérive lisse du test, voici à quelle fréquence chaque modèle a **changé son premier choix**.

- À 6,6 % des positions avec mon mécanisme.
- À 60,0 % avec l’attention standard.
- À 79,7 % avec l’attention différentielle de Ye et al.

Autrement dit, **mon modèle a gardé sa réponse environ 93 fois sur 100**, contre 40 pour le standard et 20 pour Ye. Une réponse stable peut être fausse. J’ai donc aussi évalué la probabilité accordée au mot ou fragment de mot réellement attendu. Sous cette même dérive, mon mécanisme obtient la meilleure perte moyenne sur TinyStories et WikiText-2, avec 30 initialisations par corpus.

J’ai ensuite mélangé exactement les mêmes valeurs de perturbation. Sur TinyStories, mon modèle a cette fois changé d’avis dans **73,4 %** des cas. Un contrôle simple, qui retire la moyenne de chaque vecteur, fait alors mieux sur les deux corpus. Sur TinyStories intact, c’est Ye qui obtient la meilleure perte moyenne. L’avantage observé dépend donc de la forme du bruit.

Où tester cette idée ensuite ? En spectroscopie, des longueurs d’onde voisines ont un sens physique. Si le fond du spectre dérive, cette méthode aiderait-elle à retrouver un faible pic d’absorption ? En maintenance vibratoire, réduirait-elle les fausses alertes à taux de détection identique ? Pour le vérifier, il faudrait conserver l’ordre des bandes jusqu’au calcul de l’attention et comparer la méthode aux filtres déjà utilisés sur des instruments réels.

*Liens de relecture privés.* [Code et mesures](https://github.com/Melik159/attention-coordinate-differences) · [Prépublication française](https://github.com/Melik159/attention-coordinate-differences/blob/main/paper/fr/preprint.pdf).
