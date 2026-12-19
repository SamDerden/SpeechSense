import io
from unittest.mock import patch
import unittest

from reports.ood_completion.expansion.run_expansion import dedup, key, sentiment_rows, stat
from reports.ood_completion.expansion.scope_contrasts import Case, FIXTURES, authored


class ExpansionTests(unittest.TestCase):
    def test_exact_overlap_or_wrong_polarity_cannot_silently_duplicate(self):
        rows = [Case("Синий чехол.", 0, "x"), Case("синий чехол", 1, "y")]
        self.assertEqual(dedup(rows), {})
        self.assertEqual(key("Ёлка --"), key("елка"))

    def test_authored_fixture_not_in_train(self):
        synthetic, ambiguous = authored()
        self.assertEqual(len(synthetic), 2311)
        self.assertEqual(len(ambiguous), 14)
        self.assertNotEqual(len(synthetic), len(FIXTURES))
        self.assertFalse({key(r.text) for r in synthetic} & {key(r.text) for r in FIXTURES})

    def test_frozen_split_mismatch_rejected(self):
        data = "row_id,group_id,sentiment,split,text\n1,g,2,train,Удобный чехол\n"
        with patch("gzip.open",return_value=io.StringIO(data)):
            self.assertEqual(len(sentiment_rows("opaque.csv.gz", {"1": ("train","2","g")}, 1, 0)["train"]), 1)
        with patch("gzip.open",return_value=io.StringIO(data)):
            with self.assertRaisesRegex(ValueError, "Unverified"):
                sentiment_rows("opaque.csv.gz", {"1": ("validation","2","g")}, 1, 0)

    def test_metric_orientation(self):
        m = stat([0,0,0,1],[.1,.2,.9,.1],[0,0,1,0])
        self.assertEqual(m["confusion"], [[2,1],[1,0]])
        self.assertEqual(m["far"], 1.)
        self.assertAlmostEqual(m["frr"], 1/3, places=6)


if __name__ == "__main__":
    unittest.main()
