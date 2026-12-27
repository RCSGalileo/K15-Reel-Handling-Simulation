import unittest
from collections import Counter
from analyze import evaluate, read_csv
from simulation.geometry import INITIAL, invalid, nearest
from simulation.jobs import check


class PublicResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s, cls.maps = evaluate()

    def test_pairs(self):
        pairs = Counter(
            (r["initial_ok"], r["recommended_ok"]) for r in read_csv("tasks.csv")
        )
        self.assertEqual(
            pairs, {("0", "0"): 2046, ("0", "1"): 242, ("1", "0"): 20, ("1", "1"): 2092}
        )

    def test_coverage(self):
        self.assertEqual(len(self.maps), 42)
        for mode, old, new in [("empty", 153, 169), ("random", 148, 161)]:
            self.assertEqual(self.s["initial"][mode], old)
            self.assertEqual(self.s["recommended"][mode], new)
            self.assertEqual(sum(map(len, self.maps[mode])), 195)
            for tag in ["ac", "ad", "bc", "bd"]:
                for post in range(1, 6):
                    vals = [
                        x
                        for row in self.maps[f"{mode}/{tag}/{post}"]
                        for x in row
                        if x is not None
                    ]
                    self.assertEqual(len(vals), 46 if post == 3 else 126)
                    if post == 5:
                        self.assertFalse(any(vals))
                    if mode == "empty" and post == 1:
                        self.assertTrue(all(x & 2 for x in vals))

    def test_rotation_and_overlaps(self):
        self.assertEqual(nearest(INITIAL), 1)
        self.assertEqual(nearest(INITIAL[:5] + [90]), 4)
        self.assertFalse(invalid(INITIAL))
        self.assertTrue(invalid([0, 0, 90, 1180, 300, 0]))
        self.assertTrue(invalid([460, -695, 104, 690, 300, 0]))
        self.assertTrue(invalid([1180, 300, 104, 1180, 300, 0]))

    def test_task_scope(self):
        req = dict(t=INITIAL, u="ac", p=3, mode="empty", scope="one", l=5, i=23)
        self.assertEqual(check(req), req)
        for args in [dict(l=6), dict(i=24), dict(p=2), dict(scope="invalid")]:
            with self.assertRaises(ValueError):
                check({**req, **args})


if __name__ == "__main__":
    unittest.main()
