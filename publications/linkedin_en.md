# Does my attention mechanism hold on to the right word?

*Mélik Lemariey*

In December 2023, I began studying Transformer attention. On 2 January 2024, I put a discrete form of the Leibniz product rule into a prototype. The next day I tried a different idea: compare two lists of numbers by looking at where they rise and fall together. I had to rebuild the mechanism before I could test it, because my earliest saved models never ran that calculation.

In an initial experiment on TinyStories, a collection of short stories, I introduced noise that varied smoothly from one coordinate to the next inside trained models. My model kept its first-choice token about 93 times out of 100. But if the answer was wrong to begin with, what good is keeping it?

**So I checked the word that actually appeared in the text.** Suppose the sentence continues with “door.” If the model suggests “window,” that might make sense, but it counts as a miss. An unknown word also counts as a miss. I used the same passages and disturbances, with 30 paired initializations per corpus.

**On TinyStories, the mechanism preserves correct predictions.** Before the disturbance, its first choice matched 31.54% of the words. Under the stronger smooth drift, it still matched 31.37%, compared with 16.50% for standard attention and 10.16% for the operator from Ye and colleagues. Of every 100 words it originally got right, it kept about 97. That works out to about 31 correct predictions per 100 words of text. Shuffling the exact same noise values dropped its score to 12.17%.

**WikiText-2 tells a different story.** Under the same drift, my mechanism matched just 0.28% of the words, compared with 0.42% for standard attention and 1.17% for Ye. On clean text, I found it chose the unknown symbol at 98.68% of positions where a word was expected. A model can be remarkably stable while giving an answer that is almost always unusable.

Three further tests narrowed the claim. On 512 new stories, my mechanism still finds 31.67% of the words under smooth drift, compared with 16.64% for standard attention. On WikiText-2, even when the models can spell every word, Ye remains slightly ahead on average. On Raman spectra from 15 laboratories, conventional baseline correction detects low-concentration adenine better on average in the group with the largest background changes.

*Private review links.* [Code and results](https://github.com/Melik159/attention-coordinate-differences/tree/main/results/followups) · [English preprint](https://github.com/Melik159/attention-coordinate-differences/blob/main/paper/en/preprint.pdf).
