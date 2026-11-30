# Release verification · 30 November 2026

| Check | Observed on the release tree |
|---|---|
| Operators, normalization, graph interventions, causal masking and controls | 14 CPU tests passed, including unknown-word scoring and transition denominators. |
| Data reconstruction | 10,240 training prefixes and 256 validation prefixes per corpus. Reconstructed held-out inputs and targets matched the stored digests for 512 TinyStories and 507 WikiText-2 examples. |
| Statistical replay | Source observations for 240 model–corpus–seed combinations were aggregated without retraining. All five regenerated tables/decision files matched the archived bytes. |
| End-to-end check | Seed 41001 was refitted from data on both corpora, for all four operators, using CPU PyTorch 2.7.1. The intervention arrays for every example and condition satisfied the documented tolerances. The other 29 seeds were checked from archived observations. |
| Exploratory exact-word replay | All 240 archived checkpoints were verified and rescored, with every perturbed document flip count matched to its archived observation. Offline counts reproduce accuracy, transitions and paired intervals. |
| Three follow-ups | New passages and noise for 120 frozen TinyStories models, 24 WikiText pilot fits and 40 confirmatory fits, plus 15 held-out Raman laboratories. See the [follow-up results and replay commands](results/followups/README.md). |
| Manuscript | Both stand-alone LaTeX files were compiled to six-page A4 PDFs. Table values and the reported flip rates were compared with the exported means. Intervals and decisions were checked against the paired contrasts and corrected tests. |

The release includes a [file checksum manifest](SHA256SUMS). The two measurement ZIPs include the baseline calibration, per-document metrics and their hashes. Measurements are nested by corpus, seed and operator. Each clean condition has one draw. Each perturbed condition has two draws. Earlier evidence and protocols retain their original private status. No public protocol registry or peer review is claimed.

The fixed seed intervals quantify variation across initializations conditional on these test texts and perturbation realizations. Calibration on the standard model sets the same absolute injected RMS per head across operators. Random order controls permute perturbation entries, not model weights or corpus words. The follow-up measured Raman detection across batches and laboratories. Manufacturing fault detection and isolated temporal drift on a single unchanged aliquot remain open.
