# Ce que Leibniz m’a amené à tester dans l’attention des Transformers

*Mélik Lemariey*

En décembre 2023, je me suis intéressé au mécanisme d’attention des Transformers. Ma première expérience consistait à prendre une phrase et à soustraire, pour chaque paire de tokens voisins, les vecteurs que le modèle leur associait. En regardant ces écarts, une autre question m’est venue. L’attention compare deux vecteurs, une requête et une clé. Que pourrait-on apprendre en regardant comment varie leur produit ?

C’est là que la règle du produit de Leibniz est entrée dans mon travail. Quand deux quantités changent, chacune contribue au changement de leur produit. Si l’on compare deux mesures séparées par un pas fini, on peut aussi isoler ce qui vient de leur changement conjoint. Le 2 janvier 2024, j’en ai intégré une forme discrète dans un prototype.

Le lendemain, j’ai essayé une idée différente, et c’est celle que j’ai pu tester depuis. Prenez deux petites suites de nombres. Regardez où chacune monte et où elle descend. Si les deux montent ou descendent aux mêmes endroits, ces mouvements contribuent positivement à leur score. Ajoutez maintenant 10 à chaque valeur d’une suite. Son niveau a changé, tous ses écarts entre voisins sont restés identiques. Dans le modèle, les voisins sont les coordonnées *à l’intérieur* de chaque requête ou clé.

**J’ai dû écarter mes premiers scores.** Quatre classifieurs que j’avais sauvegardés en janvier calculaient en réalité une moyenne des représentations avant la prédiction. Le code d’attention existait, mais ces modèles ne l’exécutaient pas. J’ai donc reconstruit le mécanisme et comparé ce qui se passe effectivement dans le graphe.

**Quand cette idée est-elle utile ?** J’ai confronté mon mécanisme à l’attention standard, au *Differential Transformer* de Ye et ses collègues, et à un contrôle simple qui retire la moyenne de chaque vecteur. Sur deux corpus de texte et 30 initialisations par corpus, j’ai introduit une perturbation connue à l’intérieur des modèles déjà entraînés. Elle changeait progressivement d’une coordonnée à la suivante.

Sur TinyStories, à l’intensité la plus forte du test, le premier choix du modèle pour le token suivant a changé à **6,6 %** des positions avec mon mécanisme, à **60,0 %** avec l’attention standard et à **79,7 %** avec celle de Ye. Ce sont des changements d’avis par rapport à la prédiction initiale de chaque modèle. La perte, qui tient aussi compte du token réellement attendu, favorise également mon mécanisme sous cette perturbation, sur TinyStories et sur WikiText-2.

J’ai ensuite gardé **exactement les mêmes valeurs** de perturbation et mélangé leur ordre. Sur TinyStories, les 6,6 % sont devenus **73,4 %**. Le simple centrage a alors obtenu une meilleure perte sur les deux corpus. Et sur le texte TinyStories intact, c’est Ye qui obtient la meilleure perte moyenne. L’ordre des coordonnées explique pourquoi la première expérience mérite d’être prise au sérieux et pourquoi il serait imprudent de la généraliser.

**Où chercher une utilité concrète ?** Je commencerais par la spectroscopie. Deux longueurs d’onde voisines ont une relation physique. Si la ligne de base d’un instrument dérive, est-ce que comparer les variations locales aide à retrouver un faible pic d’absorption ? En maintenance vibratoire, je poserais une autre question mesurable : à taux de détection de pannes identique, réduit-on les fausses alertes lorsque le fond du spectre change ? Il faudrait conserver l’ordre des bandes jusqu’au calcul d’attention, tester sur des dérives réellement mesurées et comparer avec les filtres habituels des spécialistes du signal.

Aujourd’hui, j’ai une réponse expérimentale sur deux corpus de texte, avec quatre mécanismes comparés dans de petits modèles de langage. Ce que j’aimerais mesurer ensuite, c’est à quelle fréquence cette situation se présente sur un instrument réel.

*Liens de relecture, accès privé.* [Code et mesures](https://github.com/Melik159/attention-coordinate-differences) · [Prépublication française](https://github.com/Melik159/attention-coordinate-differences/blob/main/paper/fr/preprint.pdf).
