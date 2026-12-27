import numpy as np


class SceneScorer:
    """Reuse only byte-identical complete scoring batches within one scene.

    Candidate order, padding, batch shape, and dtype are part of the key.
    Never cache individual scores across different candidate contexts.
    """

    def __init__(self, model, memoize):
        self.model, self.memoize = model, memoize
        self.cache = {}
        self.calls = self.hits = self.slots = 0

    def score(self, proposals, encoded):
        array = np.ascontiguousarray(proposals)
        key = (array.shape, array.dtype.str, array.tobytes())
        if self.memoize and key in self.cache:
            self.hits += 1
            return self.cache[key]
        result = self.model.score(proposals, encoded)
        self.calls += 1
        self.slots += int(np.prod(array.shape[:-2]))
        if self.memoize:
            self.cache[key] = result
        return result
