---
title: "When do differences between attention coordinates stabilize predictions?"
subtitle: "From a December 2023 question to a controlled test on two corpora"
author: "Mélik Lemariey"
date: "30 November 2026 · Independent research · Preprint for review"
lang: en
---

# Abstract

What does a Transformer gain by comparing differences between neighboring coordinates of two vectors? We compare a rule reconstructed from a private January 2024 prototype with standard attention, the two-map operator of Ye et al., and a centered dot product. On two text corpora, we train or reuse four matched models for each of 30 initializations, then perturb their queries and keys with the weights frozen. Under a unit-amplitude smooth internal drift, differencing reduces absolute test loss relative to centering by 1.529 nats per target on TinyStories and 0.097 on WikiText-2. Shuffling the same perturbation entries reverses both rankings. On clean TinyStories, Ye has the best mean loss. The observed robustness depends on the order of the coordinates and the shape of the disturbance. An exploratory exact-word follow-up finds an advantage under smooth drift on TinyStories. On WikiText-2, Ye more often predicts the word in the text.

# Origins and historical correction

In December 2023, I began investigating Transformer attention. The earliest surviving results, dated 28 December in the backups, measure how a token representation changes from one token to the next. The 231 archived BERT differences and 509 RoBERTa differences have been recalculated. A 29 December prototype weights query–key proximity by Manhattan distance. These private files document the development of the question. File modification times do not establish a public disclosure date.

On 2 January 2024, I incorporated a finite form of the Leibniz product rule into a prototype. Separate code on 3 January compares differences between coordinates of a query with those of a key. This distinction had an experimental consequence. An audit of four classifiers saved in January found mean embedding pooling followed by a dense layer on the executed path. Their original scores cannot establish attention performance. The measurements reported here come from models reconstructed and evaluated in 2026. Historical file hashes and inventories of reachable graph operations accompany the code.

\newpage

# Two mathematical operations

For a product $uv$, the Leibniz rule [5] gives $d(uv)=u\,dv+v\,du$. For a finite step, let $\Delta u=u_1-u_0$ and $\Delta v=v_1-v_0$. The mixed-endpoint expression used on 2 January gives the exact identity
$$u_1v_1-u_0v_0=u_0\Delta v+v_1\Delta u
=u_0\Delta v+v_0\Delta u+\Delta u\Delta v.$$
The prototype applies this identity coordinate by coordinate to neighbors constructed by shifting a tensor axis. This familiar rule accounts for changes in each factor and their joint variation.

The operator evaluated here comes from **3 January**. For head width $d$, let $(Dx)_j=x_{j+1}-x_j$ for $1\le j<d$. Up to temperature scaling, the score for query $q$ and key $k$ is
$$g_D(q,k)=(Dq)^\top(Dk)=q^\top L k,\qquad L=D^\top D.$$
Coordinates that rise or fall together contribute positively. A uniform shift of either vector cancels. The path Laplacian has rank $d-1$, the constant vectors as its kernel, and eigenvalues $2-2\cos(\pi j/d)$ for $j=0,\ldots,d-1$. A very smooth profile thus has little energy after differencing. Centering also removes the constant direction while weighting all orthogonal modes equally. This distinction motivates the centered control. Since Q/K projections are learned, the fixed linear transform can be absorbed into them. Our experimental question concerns geometry and inductive bias.

# Comparators and protocol

Standard attention applies a causal softmax to scaled dot products [1]. Ye et al. subtract two maps **after** softmax, with a learned coefficient and head normalization [2]. Our operator forms one map by differencing **before** the product. Each operator runs in the same small autoregressive model of width 16 and context 32. Standard, differencing, and centering have 34,816 parameters. Ye has 34,864 and two maps within one physical head. Models have identical data exposure. Exact operation counts differ.

For each corpus, 320 AdamW updates cover 10,240 training prefixes, or 327,680 targets. A vocabulary of 1,024 entries is built from training data. Temperature is selected on 256 validation prefixes. The same 30 seeds and example orders pair the models. The frozen test contains 512 TinyStories prefixes [3] and 507 WikiText-2 prefixes [4], after protocol-specific exact and near-duplicate exclusion. WikiText lines can share articles.

\newpage

# Results and falsification tests

After projection, we add equal-energy profiles to Q and K, assigning independent signs by token, head, and projection. Unit amplitude equals the root mean square of the corresponding standard-model projection on validation. This amplitude is common across operators within each head and seed. The smooth profile is the first nonconstant cosine mode. Shuffling preserves every entry of the profile. Two fixed realizations are paired. V and targets stay unchanged. A separate test replaces each eligible input ID by the unknown symbol with probability 15%.

| Corpus and condition | Standard | Ye | Differences | Centering |
|:---------------------|---------:|---:|------------:|----------:|
| TinyStories clean | 3.01991 | 3.00346 | 3.03669 | 3.01969 |
| TinyStories smooth | 4.45685 | 5.94947 | 3.05171 | 4.58108 |
| TinyStories shuffled | 4.42347 | 5.93907 | 5.35998 | 4.57154 |
| WikiText-2 clean | 3.65449 | 3.64478 | 3.65320 | 3.64872 |
| WikiText-2 smooth | 3.86040 | 3.87620 | 3.65456 | 3.75194 |
| WikiText-2 shuffled | 3.86099 | 3.86669 | 3.92272 | 3.74124 |

Mean absolute test loss in nats per target. Lower is better. Both perturbations in the table have unit amplitude.

![Mean test loss and 95% intervals over 30 initializations. Vertical scales are specific to each corpus.](robustness.pdf){width=96%}

Three hypotheses were privately recorded before measuring perturbations, after the clean results were known. The practical margin is 0.010 nat per target. All specified contrasts must pass on both corpora for a claim to succeed. We use one-sided paired t tests against the margin, the maximum component p-value for each conjunction, and Holm correction across three conjunctions. Reported two-sided 95% intervals are conditional on the sampled texts and two noise draws.

\newpage

# Interpretation

**H1, uniform offset.** Differencing has lower absolute loss than standard and Ye by the required margin on both corpora ($p_{\rm Holm}=1.56\times10^{-14}$). Centering shares its invariance. The maximum absolute change from clean output logits is below $7\times10^{-6}$ for both invariant operators.

**H2, nonconstant smooth drift.** The absolute loss advantage over centering is 1.52936 nats per target [1.40761, 1.65112] on TinyStories and 0.09738 [0.07761, 0.11715] on WikiText-2. Contrasts in degradation relative to the clean models also pass the margin ($p_{\rm Holm}=6.21\times10^{-10}$). On TinyStories, the most likely next token changes at 6.6% of positions for differencing, 60.0% for standard, and 79.7% for Ye. Each rate compares a model with its own original predictions.

**H3, masked context.** The required gain over all comparators is unconfirmed ($p_{\rm Holm}>0.99$). Shuffling the smooth drift or injecting the fastest mode favors centering on both corpora. At one-quarter amplitude, the absolute advantage over centering falls to 0.00027 on WikiText-2. Order, profile, and intensity govern the observed utility.

# Applications to test

In spectroscopy, an instrumental baseline can change across many wavelengths while a local peak carries information of interest. A prospective experiment would preserve spectral order through Q/K projection, record measured drift, then compare concentration error and detection of weak peaks. In vibration monitoring, one could retain frequency-bin order and compare false alarms at a fixed fault-detection rate on held-out machines. Centering, a conventional high-pass filter, and shuffled frequency bins would provide controls. A slow variation can itself carry the target signal, in which case removing it incurs a cost.

**Conclusion.** A simple metric stabilizes prediction under an internal disturbance of a specified shape. Its advantage reverses when the order of that disturbance is destroyed. The prevalence of such drift in learned coordinates, behavior at scale, and utility in industry remain empirical questions.

# Reproducibility and references

The [review repository](https://github.com/Melik159/attention-coordinate-differences) includes frozen protocols, code, split identifiers, per-document observations, and seed-level tables. README commands recalculate the decisions and retrain the models from verified upstream data. This independent research manuscript is circulated for review and has not been peer-reviewed.

1. Vaswani et al. (2017). *Attention Is All You Need*. NeurIPS. [Proceedings](https://papers.nips.cc/paper/7181-attention-is-all-you-need).
2. Ye et al. (7 October 2024). *Differential Transformer*, version 1. [arXiv:2410.05258v1](https://arxiv.org/abs/2410.05258v1).
3. Eldan and Li (2023). *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* [arXiv:2305.07759](https://arxiv.org/abs/2305.07759).
4. Merity et al. (2016). *Pointer Sentinel Mixture Models*. [arXiv:1609.07843](https://arxiv.org/abs/1609.07843).
5. G. W. Leibniz (1684). *Nova methodus pro maximis et minimis*. [Texte latin / Latin text](https://monadica.org/t/074-nova-methodus-pro-maximis-et-minimis-1684).

\newpage

# Exploratory follow-up — does the first choice match the written word?

First-choice stability and mean loss left an open question. When a model keeps its answer, does it keep a **correct answer**? After the original analysis we replayed all 240 frozen models on the same texts, positions and noise draws. We scored 14,456 word positions on TinyStories and 14,222 on WikiText-2. A token containing a letter is a word here, using the original lowercasing. Punctuation and pure numbers are excluded. Out-of-vocabulary words stay in the denominator and count as misses even when the model predicts the unknown symbol. A plausible alternative continuation can differ from the recorded one.

| Corpus and mechanism | Clean | Smooth drift | Same drift shuffled |
|:---------------------|------:|-------------:|--------------------:|
| TinyStories · Standard | 31.83% | 16.50% | 16.51% |
| TinyStories · Ye | 33.15% | 10.16% | 10.17% |
| TinyStories · Differences | 31.54% | 31.37% | 12.17% |
| TinyStories · Centering | 31.84% | 15.90% | 15.78% |
| WikiText-2 · Standard | 0.30% | 0.42% | 0.44% |
| WikiText-2 · Ye | 0.86% | 1.17% | 1.20% |
| WikiText-2 · Differences | 0.28% | 0.28% | 0.44% |
| WikiText-2 · Centering | 0.38% | 0.45% | 0.45% |

Percentage of written words ranked first, averaged over 30 seeds per corpus. Both interventions are at unit amplitude. Intervals below are pointwise paired 95% intervals conditional on the texts and two draws.

**TinyStories.** Under smooth drift, differencing retains 97.36% of the words it originally predicted correctly, compared with 47.32% for standard attention and 27.06% for Ye. Across all word positions it loses 0.83 percentage points of correct answers and gains back 0.66. Of its unchanged word predictions, 32.97% are correct. Its absolute advantage over standard attention is 14.86 points [14.27, 15.45]. Shuffling the drift reduces its accuracy to 12.17%.

**WikiText-2.** Under the same drift, the accuracy difference against Ye is −0.89 point [−1.08, −0.70] and against standard attention −0.13 point [−0.30, 0.03]. A subsequent diagnostic illustrates the limited value of a stable choice here. On clean text, differencing predicts the unknown symbol at 98.68% of word positions, although 39.07% of the actual words are out of vocabulary. Its favorable loss under drift does not translate into a first-choice word accuracy advantage on this corpus. Probability assigned to the target and the identity of the highest-ranked word measure different properties.

Seed-level counts, lost and repaired correct answers, and all twelve conditions are available in the [reproducibility supplement](https://github.com/Melik159/attention-coordinate-differences/tree/main/results/correctness).

\newpage

# Three further tests — replication, vocabulary and physical measurements

The decision rules were recorded before computing the three follow-up outcomes. Both language tasks evaluate exact first-choice whole words. The instrument task evaluates low-concentration adenine detection in a prespecified spectral band.

**New stories.** On 512 other TinyStories passages and four fresh noise draws, 30 paired initializations per operator score 14,469 words. Under unit smooth drift, differencing matches 31.67% of words, standard attention 16.64%, Ye 10.28% and centering 15.97%. Clean differencing matches 31.87%. It retains 97.37% of the words it initially predicted correctly. Shuffling the same drift values reduces its accuracy to 12.28%. All four prespecified contrasts clear the one-point margin under paired resampling of stories and seeds. This is a replication on independent texts and perturbations using the original frozen weights.

**Subword WikiText-2.** A shared 1,024-entry BPE vocabulary can spell every normalized test word. Each model must generate its own pieces through the word boundary. After 24 validation-selection fits and 40 fits across ten paired seeds, accuracy under drift is 5.52% for differencing, 4.01% for standard attention, 5.89% for Ye, and 4.69% for centering. The paired difference against Ye is −0.37 percentage points, 95% CI [−1.07, +0.32]. Of 2,028 frozen word cases, none of the four operators correctly generated any of the 810 previously out-of-vocabulary words under smooth drift. The ability to encode a word therefore does not ensure that these small models will predict it. The transfer criterion against all three comparators was not met.

**Measured Raman spectra.** We used the 3,516 SERS spectra from the interlaboratory study by Fornasaro et al. Weak concentrations and blanks are identified independently of the scores. The query contains intensities in wavenumber order; keys are class templates estimated without the held-out laboratory. A conventional method integrates the peak after linear baseline correction. In the high-background-change subgroup, 12 labs contain both classes (64 positive observations and 43 blanks after grouping). Sensitivity at 5% false positives, interpolated on the ROC curve and averaged across labs, is 73.96% for differencing, 86.11% for ordinary dot products, and 86.31% for corrected peak area. This configuration does not establish an application advantage. Measured changes across batches combine several sources of variation. Isolating temporal drift on a single unchanged aliquot remains open. [Original dataset](https://doi.org/10.5281/zenodo.3572359) · [Source publication](https://doi.org/10.1021/acs.analchem.9b05658).

Commands, memberships, decisions, and seed- or lab-level outcomes appear in the [three-test report](https://github.com/Melik159/attention-coordinate-differences/tree/main/results/followups).
