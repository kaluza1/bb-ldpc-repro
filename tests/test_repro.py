import math
import unittest

from bb_repro.analysis import (bracket_results, check_reference, effective_p,
                               load_json, recompute, shapes)
from bb_repro.layout import CELL, CODES, Site, describe, tanner_edges


class Topology(unittest.TestCase):
    def test_cell_order_and_ibm_offsets(self):
        self.assertEqual(CELL, {"R": (0, 1), "X": (1, 1), "Z": (0, 0), "L": (1, 0)})
        checks = {Site("X", 5, 4), Site("Z", 7, 0)}
        for code in CODES:
            got = [e for e in tanner_edges(code) if e.check in checks and e.distant]
            self.assertEqual(len(got), 4)
            self.assertEqual({e.data for e in got}, {Site("L", 8, 3), Site("R", 4, 1)})
            for n in checks:
                self.assertEqual(len([e for e in got if e.check == n]), 2)

    def test_commutation_and_rank(self):
        result = [describe(c) for c in CODES]
        self.assertEqual([(r["n"], r["k"], r["rank_Hx"], r["rank_Hz"]) for r in result],
                         [(144, 12, 66, 66), (288, 12, 138, 138)])


class Tables(unittest.TestCase):
    def test_fixed_route_definition(self):
        data = load_json("inputs.json")
        sc = shapes(data, "Two-Gross", True)
        self.assertEqual(sc["C"], (144102, 1491960, 230160039))
        self.assertEqual(sc["U"], sc["I"])
        self.assertEqual(effective_p(.0001, (1, 1, 0), .1), .0001)

    def test_direct_brackets(self):
        r = bracket_results()
        self.assertEqual([(round(x["ratio_low"]), round(x["ratio_high"])) for x in r],
                         [(125, 491), (50, 140), (374, 804), (547, 1000)])
        self.assertEqual([x["long_low_shots"] for x in r], [517, 1224, 517, 517])
        self.assertEqual([x["near_low_shots"] for x in r], [517, 517, 778, 517])

    def test_archived_tfim_table_and_ibm_table10(self):
        r = recompute()
        self.assertLess(check_reference(r["tfim99"]), 2e-8)
        for b in r["budget_details"]:
            self.assertTrue(math.isclose(sum(b["Gross"].values()), .01, rel_tol=1e-9))
            for family in b["Two-Gross"].values():
                self.assertTrue(math.isclose(sum(family["terms"].values()), .01, rel_tol=1e-9))
        for value, reported in zip(r["ibm_999"], (2.0855e-5, 7.3220e-4), strict=True):
            self.assertTrue(math.isclose(value["p_TFIM999_from_printed_table10"],
                                         reported, rel_tol=3e-5))


if __name__ == "__main__":
    unittest.main()
