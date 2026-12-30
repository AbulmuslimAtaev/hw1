import unittest

from search import Chunk, aggregate, make_chunks, search


class RankingTest(unittest.TestCase):
    def setUp(self):
        self.nodes = [
            {"section_id": "5", "parent_id": None, "tokens": 3},
            {"section_id": "5.1", "parent_id": "5", "tokens": 4},
            {"section_id": "5.1.1", "parent_id": "5.1", "tokens": 2},
            {"section_id": "6", "parent_id": None, "tokens": 6},
        ]

    def test_flat_preserves_both_sides_of_boundary(self):
        chunks = make_chunks(self.nodes, "baseline", size=5)
        self.assertEqual(chunks[0], Chunk("B0001", 0, 5, {"5": 3, "5.1": 2}))
        self.assertEqual(chunks[1].parts, {"5.1": 2, "5.1.1": 2, "6": 1})
        rows = aggregate(self.nodes, chunks, [.9, .8, .6], "baseline")
        self.assertEqual([r["section_id"] for r in rows], ["5", "5.1", "5.1.1", "6"])
        self.assertEqual(rows[1]["score"], .9)

    def test_no_lost_tokens_or_duplicates(self):
        for method in ("baseline", "structure-aware"):
            chunks = make_chunks(self.nodes, method, size=5)
            self.assertEqual([i for c in chunks for i in range(c.start, c.end)], list(range(15)))
            for c in chunks:
                self.assertEqual(c.end - c.start, sum(c.parts.values()))
                self.assertLessEqual(c.end - c.start, 5)
                if method == "structure-aware":
                    self.assertEqual(len(c.parts), 1)

    def test_two_hops_and_sibling_isolation(self):
        method = "structure-aware"
        chunks = make_chunks(self.nodes, method, size=9)
        rows = aggregate(self.nodes, chunks, [.2, .4, .9, .3], method, penalty=.05)
        self.assertEqual([r["score"] for r in rows], [.9, .85, .8, .3])
        self.assertEqual(rows[2]["source_id"], "5.1.1")
        self.assertEqual(rows[2]["chunk_id"], "S0003")

    def test_parent_keeps_stronger_direct_evidence(self):
        method = "structure-aware"
        chunks = make_chunks(self.nodes, method, size=10)
        rows = aggregate(self.nodes, chunks, [.98, .4, .9, .3], method)
        self.assertEqual(rows[0]["section_id"], "5")
        self.assertEqual(rows[0]["source_id"], "5")

    def test_exhaustive_dense_search(self):
        method = "baseline"
        chunks = make_chunks(self.nodes, method, size=5)
        vectors = [[0., 1.], [-1., 0.], [1., 0.]]
        rows = search(self.nodes, chunks, vectors, [1., 0.], method)
        self.assertEqual(rows[0]["section_id"], "6")
        self.assertEqual(rows[0]["score"], 1.)
        self.assertEqual(len(rows), len({r["section_id"] for r in rows}))

    def test_dimensionality_mismatch(self):
        chunks = make_chunks(self.nodes, "baseline", size=15)
        with self.assertRaises(ValueError):
            search(self.nodes, chunks, [[1., 0.]], [1.], "baseline")
