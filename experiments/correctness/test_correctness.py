import numpy as np

from .analyze import rates
from .score import transition_counts


def test_correctness_partitions_and_unknown_word_credit():
    target = np.array([4, 4, 4, 4, 4, 1, 9, 1])
    clean  = np.array([4, 4, 5, 5, 5, 1, 9, 5])
    after  = np.array([4, 5, 4, 5, 6, 1, 9, 1])
    # The penultimate token is punctuation; the last is an unknown word.
    words  = np.array([1, 1, 1, 1, 1, 1, 0, 1], dtype=bool)
    counts = transition_counts(clean, after, target, words)
    np.testing.assert_array_equal(counts, [[3,1,2,1,1], [1,1,1,2,2], [1,1,1,1,1]])
    metrics = rates(counts[1])
    assert metrics["accuracy"] == 2/7
    assert metrics["retain_if_correct"] == 1/2
    assert metrics["correct_if_unchanged"] == 1/3


def test_conditioning_without_a_correct_or_unchanged_word():
    metrics = rates(np.array([0,0,0,0,3]))
    assert metrics["accuracy"] == 0
    assert np.isnan(metrics["retain_if_correct"])
    assert np.isnan(metrics["correct_if_unchanged"])
