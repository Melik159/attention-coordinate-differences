# When does a language model stick with its first choice?

*Mélik Lemariey*

In December 2023, I began studying Transformer attention by looking at differences between the representations of successive words or word fragments. In the small language models I tested, my mechanism helped a model keep its prediction when neighboring coordinates experienced nearly the same shift.

On 2 January 2024, I put a discrete form of the Leibniz product rule into a prototype to describe how the product of two quantities changes. The next day I tried another idea. To compare two lists of numbers, I look at where they rise and fall together. If one list shifts from “2, 5, 4” to “12, 15, 14,” it still rises by 3 and falls by 1. My mechanism uses those differences to compute attention. I discarded my earliest scores after finding that the saved models never ran this calculation.

**What do the results mean?** Suppose a model reads “She opened the…” and suggests “door.” Keep the sentence fixed and perturb only the numbers inside the model. Does it still say “door”? On TinyStories, at the stronger of the two smooth-drift settings, here is how often each model **changed its first choice**.

- At 6.6% of positions with my mechanism.
- At 60.0% with standard attention.
- At 79.7% with differential attention from Ye et al.

In other words, **my model kept its original answer about 93 times out of 100**, compared with 40 for standard attention and 20 for Ye. A model can stick with a wrong answer. So I also evaluated the probability it assigned to the word or word fragment that actually came next. Under the same smooth disturbance, my mechanism had the lowest mean test loss on both TinyStories and WikiText-2, with 30 initializations per corpus.

Then I took the exact same disturbance values and shuffled their order. This time my model changed its choice at **73.4%** of positions on TinyStories. A simple control that subtracts the mean of each vector then did better on both corpora. On undisturbed TinyStories, Ye had the lowest mean test loss. The benefit depends on the shape of the disturbance.

Where would I test this next? In spectroscopy, neighboring wavelengths have a physical relationship. If the background drifts, could the method help recover a weak absorption peak? In vibration monitoring, could it reduce false alarms at the same fault-detection rate? To find out, I would preserve the order of the bands through the attention calculation and test the method on real instruments alongside the filters practitioners already use.

*Private review links.* [Code and measurements](https://github.com/Melik159/attention-coordinate-differences) · [English preprint](https://github.com/Melik159/attention-coordinate-differences/blob/main/paper/en/preprint.pdf).
