"""Test the rename scorer, logged outcomes and paired comparisons."""

import csv
import json
import unittest
from collections import Counter
from common import OUT, instances, runs
from audit import score
from exact import expected, exact_edit, exact_patch
from metrics import mcnemar, holm
from record_edits import record
from spanbench.runners import build_runner
from spanbench.runners.models import ScriptedModel
from spanbench.runners.ar_repair import splice_patch
from spanbench.harness import gold_response, build_model_factory
from spanbench.verifiers import verify


def data(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = instances("dev")
        cls.held = instances("held")
        cls.x = cls.dev["DC-b-mid-radia_perlman-45750"]

    def test_gold_and_real_offsets(self):
        for x in [*self.dev.values(), *self.held.values()]:
            if x.target_spans:
                self.assertTrue(exact_edit(x, gold_response(x)))
                self.assertFalse(exact_edit(x, x.template))
                self.assertFalse(exact_edit(x, expected(x) + " "))

    def test_count_counterexamples(self):
        x = self.x
        for a, b in [
            ("Hall of Solace", "Hall of Solace"),
            ("Solace Solace", ""),
            ("", "Solace Solace"),
        ]:
            obj = {"0": a, "1": b}
            doc = splice_patch(x, obj)
            self.assertTrue(verify(x, doc).ok)
            self.assertFalse(exact_edit(x, doc))
            self.assertFalse(exact_patch(x, obj))
        self.assertFalse(exact_patch(x, {"0": "Solace"}))

    def test_missing_stays_missing(self):
        r = score(self.x, "ar_repair_chat", {"raw": "x" * 800})
        self.assertIsNone(r["exact"])
        self.assertEqual(r["status"], "capped")

    def test_logger_records_parse_miss_and_stopping_rule(self):
        model = ScriptedModel(["{", json.dumps({"0": "Hall of Solace", "1": "Solace"})])
        r = record(self.x, build_runner("ar_patch", model, max_rounds=4))
        self.assertTrue(r["success"])
        self.assertFalse(r["terminal_exact"])
        self.assertIsNone(r["rounds"][0]["document"])
        self.assertIn("Hall of Hall of Solace", r["rounds"][1]["document"])
        self.assertEqual(len(r["rounds"]), 2)

    def test_full_logger(self):
        for runner in ["ar_patch", "ar_repair", "dllm_targets", "dllm_native", "dllm_revise"]:
            model = build_model_factory(
                "oracle" if runner.startswith("ar_") else "oracle-dllm", runner
            )(self.x)
            r = record(self.x, build_runner(runner, model, max_rounds=1))
            self.assertTrue(r["terminal_exact"], runner)
            a = r["rounds"][0]
            self.assertEqual(a["byte_exact"], runner != "ar_repair")
            if runner.startswith("dllm"):
                self.assertGreater(len(a["raw_full"]), 800)
                self.assertEqual(a["document"], expected(self.x))

    def test_paired_statistics(self):
        self.assertEqual(mcnemar(16, 1), 36 / 2**17)
        self.assertEqual(mcnemar(0, 0), 1.0)
        rows = [dict(flip=v) for v in (0.03, 0.01, 0.2)]
        holm(rows)
        self.assertEqual([r["holm"] for r in rows], [0.06, 0.03, 0.2])

    def test_reconciliation(self):
        a = data("locality_rounds")
        self.assertEqual(len(a), 3050)
        self.assertEqual(
            Counter(r["status"] for r in a),
            dict(parsed=657, parse_error=58, header_only=1535, capped=800),
        )
        self.assertTrue(all(r["exact"] != "1" or r["old"] == "1" for r in a))
        for split, x, n, ub, confirmed in [
            ("dev", self.dev, 100, 61, 5),
            ("held", self.held, 86, 53, 4),
        ]:
            r = runs(split, x)
            patch = [
                e
                for e in a
                if e["split"] == split
                and e["system"] == "ar_patch_chat"
                and e["terminal"] == "1"
            ]
            self.assertEqual(sum(int(e["exact"]) for e in patch), n)
            self.assertEqual(len(patch), len(r["ar_patch_chat"]))
            full = [
                e
                for e in a
                if e["split"] == split
                and e["system"] == "ar_repair_chat"
                and e["terminal"] == "1"
            ]
            self.assertEqual(sum(int(e["upper"]) for e in full), ub)
            self.assertEqual(sum(e["exact"] == "1" for e in full), confirmed)
            # Ignoring prefix conflicts gives a separate upper bound.
            possible = sum(
                t["success"] and t["details"]["verify"]["ucr"] == 0
                for i, t in r["ar_repair_chat"].items()
                if x[i].target_spans
            )
            self.assertLess(possible, n)
            self.assertEqual(possible, ub + 5)
            self.assertTrue(
                all(len(t["rounds"][-1]["raw"]) == 800 for t in r["window_targets"].values())
            )

    def test_calibration(self):
        rows = data("probes")
        self.assertEqual(
            sum(r["probe"] == "repeat" and r["accepted"] == "1" for r in rows), 1662
        )
        self.assertFalse(
            any(
                r["accepted"] == "1"
                and r["probe"]
                in ("empty", "duplicate_parameter", "inconsistent", "extra", "misplaced")
                for r in rows
            )
        )
        for key, hits in [("ar_seq", 25), ("ar_seq_chat", 27)]:
            a = [r for r in data("propagate") if r["k"] == "8" and r["system"] == key]
            self.assertEqual(len(a), 29)
            self.assertEqual(sum(int(r["propagate"]) for r in a), hits)


if __name__ == "__main__":
    unittest.main(verbosity=2)
