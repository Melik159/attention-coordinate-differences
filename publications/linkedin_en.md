# What Leibniz led me to test in Transformer attention

*Mélik Lemariey*

In December 2023, I began looking into Transformer attention. My first experiment was to take a sentence and subtract the representations of each pair of neighboring tokens. Looking at those differences led me to another question. Attention compares two vectors, a query and a key. What could I learn by looking at how their product changes?

That was where the Leibniz product rule came in. When two quantities change, each contributes to the change in their product. With a finite step between observations, we can also isolate the contribution from both quantities changing together. On 2 January 2024, I put a discrete form of that rule into a prototype.

The next day I tried a different idea, the one I have since been able to test. Take two short lists of numbers. Look at where each rises and where it falls. If both rise or fall in the same places, those movements contribute positively to their score. Now add 10 to every entry in one list. Its level has changed, yet every difference between neighbors is exactly the same. In my model the neighbors are coordinates *inside* a query or a key.

**I had to discard my earliest scores.** Four classifiers I saved in January turned out to average the embeddings before making a prediction. I had written the attention code, but those classifiers never executed it. I rebuilt the mechanism and checked which computations actually influenced its output.

**When does the idea help?** I compared my mechanism with standard attention, the two-map operator from Ye and colleagues’ *Differential Transformer*, and a simple control that subtracts each vector’s mean. On two text corpora, with 30 paired initializations per corpus, I injected a known disturbance into each trained model. The disturbance varied smoothly from one coordinate to the next.

On TinyStories, at the stronger intensity, the model changed its first choice for the next token at **6.6%** of positions with my mechanism, **60.0%** with standard attention, and **79.7%** with Ye’s operator. Each percentage counts changes from that model’s original choice. Test loss, which also considers the token that actually came next, favored my mechanism under this disturbance on both TinyStories and WikiText-2.

Then I took **exactly the same disturbance values** and shuffled their order. On TinyStories the 6.6% became **73.4%**. Simple centering now gave a lower loss on both corpora. On undisturbed TinyStories, Ye had the best mean loss. Coordinate order is what makes the first experiment worth taking seriously and what limits how far the finding travels.

**Where would I look for a practical use?** I would start with spectroscopy, where neighboring wavelengths have a physical relationship. If an instrument’s baseline drifts, could comparing local changes help recover a weak absorption peak? For vibration monitoring, I would ask a different measurable question. At the same fault-detection rate, could we reduce false alarms when the background spectrum shifts? Either experiment would need to preserve frequency or wavelength order through the attention projection, record real disturbances, and include the conventional filters a signal engineer would already use.

I now have an experimental answer on two text corpora, comparing four mechanisms in small language models. What I would like to measure next is how often this particular situation arises in a real instrument.

*Private review links.* [Code and measurements](https://github.com/Melik159/attention-coordinate-differences) · [English preprint](https://github.com/Melik159/attention-coordinate-differences/blob/main/paper/en/preprint.pdf).
