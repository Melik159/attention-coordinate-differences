# Mon mécanisme d’attention garde-t-il le bon mot ?

*Mélik Lemariey*

En décembre 2023, j’ai commencé à étudier l’attention des Transformers. Le 2 janvier 2024, j’ai intégré dans un prototype une forme discrète de la règle du produit de Leibniz. Le lendemain, j’ai essayé une autre idée : comparer deux suites de nombres en regardant où elles montent et descendent ensemble. J’ai dû reconstruire ce mécanisme avant de le tester, car mes premiers modèles sauvegardés n’exécutaient pas ce calcul.

Dans une première expérience sur TinyStories, un corpus de courtes histoires, j’ai introduit dans les modèles déjà entraînés un bruit qui varie progressivement d’une coordonnée à la suivante. Mon modèle a gardé son premier choix de token environ 93 fois sur 100. Mais si sa réponse était fausse au départ, à quoi sert de la garder ?

**J’ai donc vérifié le mot effectivement écrit.** Imaginez que la phrase continue par « porte ». Si le modèle propose « fenêtre », cela peut avoir du sens, mais le test compte une erreur. Il en compte aussi une si le mot du texte est inconnu du modèle. J’ai repris les mêmes passages et les mêmes perturbations, avec 30 initialisations par corpus.

**Sur TinyStories, mon mécanisme protège des réponses justes.** Avant la perturbation, il retrouve 31,54 % des mots. Sous la dérive lisse la plus forte du test, il en retrouve encore 31,37 %, contre 16,50 % pour l’attention standard et 10,16 % pour celle de Ye et ses collègues. Sur 100 mots qu’il prédisait correctement au départ, il en garde environ 97. Cela représente environ 31 bonnes réponses sur 100 mots du texte. Si je mélange les mêmes valeurs de bruit, son score tombe à 12,17 %.

**Sur WikiText-2, le résultat change.** Avec la même dérive, mon mécanisme ne retrouve que 0,28 % des mots, contre 0,42 % pour le standard et 1,17 % pour Ye. En regardant ses sorties sur le texte intact, j’ai constaté qu’il choisissait le symbole « inconnu » à 98,68 % des positions où un mot était attendu. Un modèle peut donc être très stable tout en donnant presque toujours une réponse inutilisable.

Trois essais ont précisé la portée de ce résultat. Sur 512 nouvelles histoires, mon mécanisme retrouve encore 31,67 % des mots sous dérive lisse, contre 16,64 % pour le standard. Sur WikiText-2, même en permettant aux modèles d’épeler chaque mot, Ye reste légèrement devant en moyenne. Sur des spectres Raman de 15 laboratoires, la méthode classique corrigeant le fond détecte mieux l’adénine à faible concentration dans le groupe où le fond change le plus.

*Liens de relecture privés.* [Code et résultats](https://github.com/Melik159/attention-coordinate-differences/tree/main/results/followups) · [Prépublication française](https://github.com/Melik159/attention-coordinate-differences/blob/main/paper/fr/preprint.pdf).
