import unittest

from bio_scanner.study_summary import Fact, SECTIONS, build_summary


class StudySummaryTests(unittest.TestCase):
    def setUp(self):
        self.facts = [Fact(section, section, f"Measured {section} result.", True,
                           "One measured result" if section == "ridges" else None) for section in SECTIONS]
        self.plan = {"sections": {section: [section] for section in SECTIONS}}

    def test_accepted_plan_uses_only_the_verified_sentences(self):
        result = build_summary(self.plan, self.facts, "gemma4")
        self.assertEqual([section["facts"][0] for section in result["sections"]],
                         [fact.sentence for fact in self.facts])
        self.assertEqual(result["model"], "gemma4")
        self.assertEqual(result["highlights"], ["One measured result"])

    def test_unverified_claim_or_missing_limit_is_rejected(self):
        self.plan["sections"]["limits"] = ["limits", "Recognized a person with 100% accuracy"]
        with self.assertRaises(ValueError):
            build_summary(self.plan, self.facts, "gemma4")
        self.plan["sections"]["limits"] = []
        with self.assertRaises(ValueError):
            build_summary(self.plan, self.facts, "gemma4")
