---
title: "Quand les différences entre coordonnées d’attention stabilisent-elles les prédictions ?"
subtitle: "D’une question de décembre 2023 à un test contrôlé sur deux corpus"
author: "Mélik Lemariey"
date: "30 novembre 2026 · Recherche indépendante · Prépublication pour relecture"
lang: fr
---

# Résumé

Que gagne un Transformer à comparer les écarts entre coordonnées voisines de deux vecteurs ? Nous confrontons cette règle, reconstruite à partir d’un prototype privé de janvier 2024, à l’attention standard, à l’opérateur à deux cartes de Ye et al. et à un produit scalaire centré. Sur deux corpus de texte, nous entraînons ou réutilisons quatre modèles appariés pour chacune de 30 initialisations, puis perturbons leurs requêtes et leurs clés à poids gelés. Sous une dérive interne lisse d’amplitude unitaire, la règle de différences réduit la perte de test par rapport au centrage de 1,529 nat par cible sur TinyStories et de 0,097 sur WikiText-2. Une permutation des mêmes valeurs inverse les deux classements. Sur TinyStories intact, Ye obtient la meilleure moyenne. La robustesse observée dépend donc de l’ordre des coordonnées et de la forme de la perturbation. Un complément exploratoire sur le mot exact retrouve un bénéfice sous dérive lisse sur TinyStories. Sur WikiText-2, Ye prédit plus souvent le mot écrit.

# Origine de la question et correction historique

En décembre 2023, je me suis intéressé au mécanisme d’attention des Transformers. Mes premières traces conservées, datées du 28 décembre dans les sauvegardes, mesurent comment le vecteur d’un token change lorsqu’on passe au suivant. Les 231 différences BERT et les 509 différences RoBERTa conservées ont été recalculées. Le 29 décembre, un prototype pondère la proximité entre requête et clé par la distance de Manhattan. Ces fichiers privés documentent un parcours de recherche. Leurs dates de modification ne constituent pas une date de publication.

Le 2 janvier 2024, j’ai introduit dans un prototype une forme discrète de la règle du produit de Leibniz. Le 3 janvier, un autre code compare les différences entre coordonnées de la requête et celles de la clé. La distinction a eu une conséquence expérimentale. L’audit de quatre classifieurs sauvegardés en janvier a retrouvé une moyenne des embeddings suivie d’une couche dense dans le graphe exécuté. Leurs anciens scores ne permettent donc aucune attribution à l’attention. Les résultats présentés ici proviennent de modèles reconstruits et évalués en 2026. Les empreintes des pièces historiques et les inventaires d’opérations sont fournis avec le code.

\newpage

# Deux opérations mathématiques

Si une relation est un produit $uv$, la règle de Leibniz [5] donne $d(uv)=u\,dv+v\,du$. Pour un pas fini, en posant $\Delta u=u_1-u_0$ et $\Delta v=v_1-v_0$, la forme aux extrémités utilisée le 2 janvier donne exactement
$$u_1v_1-u_0v_0=u_0\Delta v+v_1\Delta u
=u_0\Delta v+v_0\Delta u+\Delta u\Delta v.$$
Le prototype applique l’identité composante par composante à des voisins construits par décalage d’un axe. Cette règle connue permet de distinguer ce qui change dans chaque facteur et ce qui change conjointement.

Le mécanisme évalué ici provient du **3 janvier**. Pour une tête de largeur $d$, posons $(Dx)_j=x_{j+1}-x_j$ pour $1\le j<d$. À un facteur de température près, le score d’une requête $q$ et d’une clé $k$ vaut
$$g_D(q,k)=(Dq)^\top(Dk)=q^\top L k,\qquad L=D^\top D.$$
Deux vecteurs qui montent ou descendent aux mêmes endroits produisent des contributions positives. Le décalage uniforme de chaque vecteur s’annule. Le laplacien du chemin a rang $d-1$, avec pour noyau les vecteurs constants et pour valeurs propres $2-2\cos(\pi j/d)$, $j=0,\ldots,d-1$. Un profil très lisse a ainsi une faible énergie après différenciation. Un centrage élimine aussi la constante, tout en conservant tous les modes orthogonaux avec le même poids. Cette différence motive le contrôle centré. Les axes Q/K étant appris, la transformation linéaire fixe peut être absorbée dans les projections. La question expérimentale porte sur la géométrie et le biais d’apprentissage.

# Comparateurs et protocole

L’attention standard applique un softmax causal aux produits scalaires mis à l’échelle [1]. Ye et al. soustraient deux cartes **après** leurs softmax, avec un coefficient appris et une normalisation de tête [2]. Notre opérateur forme une seule carte en différenciant **avant** le produit. Chaque opérateur est inséré dans le même petit modèle autorégressif, de largeur 16 et de contexte 32. Standard, différences et centrage ont 34 816 paramètres. Ye en a 34 864, avec deux cartes dans une tête physique. L’exposition aux données est identique. Le coût exact des opérateurs diffère.

Pour chaque corpus, 320 mises à jour AdamW traitent 10 240 préfixes d’entraînement, soit 327 680 cibles. Le vocabulaire de 1 024 entrées est construit sur l’entraînement. La température se choisit sur 256 préfixes de validation. Les mêmes 30 seeds et le même ordre des exemples apparient les modèles. Le test figé contient 512 préfixes TinyStories [3] et 507 WikiText-2 [4], après exclusion des doublons et quasi-doublons selon le protocole. Des lignes WikiText peuvent provenir du même article.

\newpage

# Résultats et tests de falsification

Après projection, nous ajoutons à Q et K des profils de même énergie, à signes indépendants par token, tête et projection. L’amplitude unitaire correspond à la racine de la moyenne des carrés de la projection standard sur validation. Elle est partagée entre opérateurs pour chaque tête et chaque seed. La forme lisse est le premier mode cosinus non constant. Le contrôle permuté en conserve toutes les valeurs. Deux réalisations fixes sont appariées. V et les cibles restent identiques. Un test distinct remplace 15 % des entrées éligibles en espérance par le symbole inconnu.

| Corpus et condition | Standard | Ye | Différences | Centrage |
|:--------------------|---------:|---:|------------:|---------:|
| TinyStories intact | 3,01991 | 3,00346 | 3,03669 | 3,01969 |
| TinyStories, lisse | 4,45685 | 5,94947 | 3,05171 | 4,58108 |
| TinyStories, permutée | 4,42347 | 5,93907 | 5,35998 | 4,57154 |
| WikiText-2 intact | 3,65449 | 3,64478 | 3,65320 | 3,64872 |
| WikiText-2, lisse | 3,86040 | 3,87620 | 3,65456 | 3,75194 |
| WikiText-2, permutée | 3,86099 | 3,86669 | 3,92272 | 3,74124 |

Moyennes des pertes de test en nats par cible. Une valeur faible est préférable. Les deux perturbations du tableau sont d’amplitude unitaire.

![Perte de test moyenne et intervalles à 95 % sur 30 initialisations. Les échelles verticales sont propres à chaque corpus.](robustness.pdf){width=96%}

Trois hypothèses ont été consignées en privé avant la mesure des perturbations, après connaissance des résultats sur texte intact. Le critère pratique est 0,010 nat par cible. Pour chaque hypothèse, tous les contrastes requis doivent passer sur les deux corpus. Nous utilisons des tests t appariés unilatéraux contre le seuil, le maximum des valeurs p pour chaque conjonction, puis la correction de Holm sur les trois hypothèses. Les intervalles bilatéraux à 95 % rapportés sont conditionnels aux textes et aux deux tirages de bruit.

\newpage

# Portée des résultats

**H1, décalage uniforme.** La perte absolue avec différences est inférieure à celles du standard et de Ye aux seuils prévus sur les deux corpus ($p_{\rm Holm}=1{,}56\times10^{-14}$). Le centrage partage cette invariance. L’écart maximal entre sorties propres et perturbées reste inférieur à $7\times10^{-6}$ pour les deux mécanismes invariants.

**H2, dérive lisse non constante.** Le gain de perte absolue sur le centrage est de 1,52936 nat par cible [1,40761 ; 1,65112] sur TinyStories et de 0,09738 [0,07761 ; 0,11715] sur WikiText-2. Les différences de dégradation par rapport à chaque modèle intact passent aussi le seuil ($p_{\rm Holm}=6{,}21\times10^{-10}$). Sur TinyStories, la prédiction la plus probable change à 6,6 % des positions avec les différences, à 60,0 % avec le standard et à 79,7 % avec Ye. Cette mesure compare chaque modèle à sa propre prédiction initiale.

**H3, contexte masqué.** L’avantage requis contre tous les comparateurs n’est pas confirmé ($p_{\rm Holm}>0{,}99$). Permuter la dérive lisse ou injecter le mode le plus rapide favorise le centrage sur les deux corpus. À un quart de l’amplitude, le gain absolu sur le centrage tombe à 0,00027 sur WikiText-2. L’ordre, la forme et l’intensité gouvernent l’utilité.

# Applications à éprouver

En spectroscopie, une ligne de base instrumentale peut évoluer sur de nombreuses longueurs d’onde tandis qu’un pic local porte l’information d’intérêt. L’expérience pertinente serait de maintenir l’ordre spectral jusqu’à Q/K, d’enregistrer des dérives mesurées, puis de comparer l’erreur de concentration et la détection des pics faibles. En maintenance vibratoire, on peut garder les bandes dans l’ordre des fréquences et comparer les fausses alertes à taux de détection de défaut fixé, sur des machines tenues hors entraînement. Le centrage, un filtre passe-haut classique et la permutation des bandes seraient des témoins décisifs. Une variation lente peut aussi contenir le signal recherché. Sa suppression serait alors un coût.

**Conclusion.** Une métrique simple stabilise la prédiction sous une perturbation interne de forme spécifiée et son avantage s’inverse quand on détruit l’ordre de cette perturbation. La fréquence de telles dérives dans les coordonnées apprises, le comportement à grande échelle et la validité industrielle restent à mesurer.

# Reproductibilité et références

Le [dépôt de relecture](https://github.com/Melik159/attention-coordinate-differences) contient les protocoles figés, le code, les identifiants des partitions, les observations par document et les tables par seed. Les commandes du README recalculent les décisions et réentraînent les modèles sur données amont vérifiées. Ce manuscrit de recherche indépendant est communiqué pour relecture et n’a pas été évalué par les pairs.

1. Vaswani et al. (2017). *Attention Is All You Need*. NeurIPS. [Actes](https://papers.nips.cc/paper/7181-attention-is-all-you-need).
2. Ye et al. (7 octobre 2024). *Differential Transformer*, première version. [arXiv:2410.05258v1](https://arxiv.org/abs/2410.05258v1).
3. Eldan et Li (2023). *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* [arXiv:2305.07759](https://arxiv.org/abs/2305.07759).
4. Merity et al. (2016). *Pointer Sentinel Mixture Models*. [arXiv:1609.07843](https://arxiv.org/abs/1609.07843).
5. G. W. Leibniz (1684). *Nova methodus pro maximis et minimis*. [Texte latin / Latin text](https://monadica.org/t/074-nova-methodus-pro-maximis-et-minimis-1684).

\newpage

# Complément exploratoire — le premier choix est-il le mot écrit ?

La stabilité du premier choix et la perte moyenne laissaient une question ouverte. Un modèle qui conserve sa réponse conserve-t-il **une bonne réponse** ? Après l’analyse initiale, nous avons relu les sorties des 240 modèles gelés sur les mêmes textes, positions et tirages de bruit. Le comptage porte sur 14 456 positions de mots sur TinyStories et 14 222 sur WikiText-2. Un mot contenant une lettre compte, après la même mise en minuscules qu’à l’entraînement. La ponctuation et les nombres seuls sont exclus. Un mot absent du vocabulaire reste dans le dénominateur et vaut une erreur, même si le modèle propose le symbole « inconnu ». Une autre suite plausible peut différer de celle effectivement écrite.

| Corpus et mécanisme | Intact | Dérive lisse | Même dérive permutée |
|:--------------------|------:|-------------:|---------------------:|
| TinyStories · Standard | 31,83 % | 16,50 % | 16,51 % |
| TinyStories · Ye | 33,15 % | 10,16 % | 10,17 % |
| TinyStories · Différences | 31,54 % | 31,37 % | 12,17 % |
| TinyStories · Centrage | 31,84 % | 15,90 % | 15,78 % |
| WikiText-2 · Standard | 0,30 % | 0,42 % | 0,44 % |
| WikiText-2 · Ye | 0,86 % | 1,17 % | 1,20 % |
| WikiText-2 · Différences | 0,28 % | 0,28 % | 0,44 % |
| WikiText-2 · Centrage | 0,38 % | 0,45 % | 0,45 % |

Pourcentage de mots écrits retrouvés au premier choix, en moyenne sur 30 seeds par corpus. Les perturbations sont d’amplitude unitaire. Les intervalles ci-dessous sont des IC appariés ponctuels à 95 %, conditionnels aux textes et aux deux tirages.

**TinyStories.** Sous dérive lisse, la différenciation conserve 97,36 % des mots qu’elle prédisait correctement au départ, contre 47,32 % pour le standard et 27,06 % pour Ye. Sur l’ensemble des positions de mots, elle perd 0,83 point de bonnes réponses et en regagne 0,66. Parmi ses réponses inchangées, 32,97 % sont correctes. L’avantage absolu sur le standard atteint 14,86 points [14,27 ; 15,45]. Le contrôle permuté fait tomber l’exactitude à 12,17 %.

**WikiText-2.** Sous la même dérive, la différence d’exactitude par rapport à Ye est de −0,89 point [−1,08 ; −0,70] et celle par rapport au standard de −0,13 point [−0,30 ; 0,03]. Un diagnostic ultérieur montre pourquoi une prédiction inchangée peut ici avoir peu de valeur. Sur texte intact, la différenciation propose « inconnu » à 98,68 % des positions de mots, alors que 39,07 % des mots écrits sont hors vocabulaire. Le gain de perte observé sous dérive sur ce corpus ne se traduit donc pas par un avantage sur le premier mot prédit. La probabilité attribuée à la cible et le mot classé premier mesurent deux propriétés distinctes.

Les comptages par seed, les corrections et pertes de réponses justes ainsi que les douze conditions sont disponibles dans le [complément de reproductibilité](https://github.com/Melik159/attention-coordinate-differences/tree/main/results/correctness).

\newpage

# Trois tests complémentaires — réplication, vocabulaire et mesures physiques

Les règles de décision ont été consignées avant le calcul des scores des trois essais. Les deux tests linguistiques mesurent le mot entier retrouvé au premier choix. L’essai sur instrument mesure la détection d’adénine à faible concentration dans une bande spectrale définie avant analyse.

**Nouvelles histoires.** Sur 512 autres passages de TinyStories et quatre nouveaux tirages du bruit, les 30 initialisations appariées de chaque opérateur évaluent 14 469 mots. Sous dérive lisse unitaire, la différenciation retrouve 31,67 % des mots, le standard 16,64 %, Ye 10,28 % et le centrage 15,97 %. Sans ajout, la différenciation en retrouve 31,87 %. Elle conserve 97,37 % des mots initialement justes. La permutation des mêmes valeurs ramène son exactitude à 12,28 %. Les quatre contrastes dépassent la marge prévue d’un point, après rééchantillonnage apparié des histoires et des seeds. Il s’agit d’une réplication sur des textes et des perturbations indépendants, avec les poids d’origine.

**WikiText-2 en sous-mots.** Un vocabulaire BPE commun de 1 024 entrées permet d’épeler tout mot normalisé du test. Chaque modèle doit générer lui-même les morceaux jusqu’à la fin du mot. Après 24 entraînements de sélection sur validation et 40 entraînements sur dix seeds appariés, les résultats sous dérive sont de 5,52 % pour la différenciation, 4,01 % pour le standard, 5,89 % pour Ye et 4,69 % pour le centrage. L’écart apparié avec Ye est de −0,37 point, IC à 95 % [−1,07 ; +0,32]. Sur 2 028 positions gelées, les quatre opérateurs échouent sur les 810 mots hors de l’ancien vocabulaire sous dérive lisse. Pouvoir épeler ces mots ne garantit donc pas que ces petits modèles les trouvent. Le critère de transfert aux trois comparateurs n’est pas atteint.

**Spectres Raman mesurés.** Nous avons utilisé les 3 516 spectres SERS de l’étude interlaboratoires de Fornasaro et al. Les faibles concentrations et les blancs sont identifiés indépendamment du score. Une requête contient les intensités par nombre d’onde, les clés sont des gabarits de classes appris sans le laboratoire de test. Une mesure conventionnelle intègre le pic après correction linéaire du fond. Dans le sous-groupe à fort changement de fond, 12 laboratoires disposent des deux classes (64 observations positives et 43 blancs après regroupement). La sensibilité à 5 % de fausses alertes, interpolée sur les courbes ROC puis moyennée entre laboratoires, est de 73,96 % pour la différenciation, 86,11 % pour le standard et 86,31 % pour l’aire corrigée. Aucun bénéfice applicatif n’est établi dans cette configuration. Les changements mesurés entre lots combinent plusieurs sources de variation. Une dérive temporelle isolée sur une même cuve reste à tester. [Données originales](https://doi.org/10.5281/zenodo.3572359) · [Publication source](https://doi.org/10.1021/acs.analchem.9b05658).

Les commandes, partitions, décisions et résultats par seed ou par laboratoire sont conservés dans le [rapport des trois essais](https://github.com/Melik159/attention-coordinate-differences/tree/main/results/followups).
