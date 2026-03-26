import collections

class Vocab:
    def __init__(self, words, vocab_size=10000):
        counts = collections.Counter(words)
        self.vocab = [w for w, _ in counts.most_common(vocab_size - 1)]
        self.vocab.append('<UNK>')
        self.word_to_idx = {w: i for i, w in enumerate(self.vocab)}
        self.idx_to_word = {i: w for i, w in enumerate(self.vocab)}
        self.word_counts = counts