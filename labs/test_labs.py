import unittest
from collections import Counter
from math import log
from pathlib import Path
from unittest.mock import patch

from bigram import fit, loss
from notes import Chunk, generate, search, terms
from sampling import nucleus, softmax


class LabTests(unittest.TestCase):
    def test_temperature(self):
        cold = softmax([1003, 1001, 1000.1], 0.5)
        self.assertAlmostEqual(sum(cold), 1)
        self.assertGreater(cold[0], softmax([3, 1, .1], 2)[0])
        with self.assertRaises(ValueError):
            softmax([1, 0], 0)

    def test_threshold(self):
        dist = dict(zip("abcdefgh", [.35, .28, .15, .08, .05, .04, .03, .02]))
        for p, size in [(.01, 1), (.86, 4), (.90, 5), (.92, 6), (1, 8)]:
            self.assertEqual(len(nucleus(dist, p)), size)
        with self.assertRaises(ValueError):
            nucleus(dist, 0)

    def test_smoothing(self):
        counts = Counter({("a", "b"): 2, ("a", "c"): 1})
        model, size = fit(counts)
        self.assertEqual(size, 3)
        self.assertAlmostEqual(sum(model("a", b) for b in "bc?"), 1)
        self.assertAlmostEqual(loss(Counter({("x", "?"): 1}), model), log(size))

    def test_ranking(self):
        chunks = [Chunk(Path(name), 1, text, terms(name), terms(text))
                  for name, text in [("甲", "KV"), ("甲", "KV Cache"), ("乙", "Cache")]]
        self.assertEqual(search(chunks, "索引", 3), [])
        self.assertEqual(search(chunks, "KV Cache", 3, True), [])
        self.assertEqual(search(chunks, "kv cache", 3), chunks[1:])
        self.assertEqual(search(chunks, "kv cache", 1), chunks[1:2])

    @patch("notes.HTTPConnection")
    def test_service_failure(self, connection):
        client = connection.return_value
        client.getresponse.return_value.status = 503
        with self.assertRaisesRegex(SystemExit, "503"):
            generate("问题", "资料")
        client.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
