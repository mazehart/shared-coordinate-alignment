"""Exercise the v1/v2 CSV audit in memory, without model files or result caches."""
import csv
import io
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

from tools import indirect_six_report as report

CAPITAL = "What is the capital of this person's country of birth?"
UNIVERSITY = "What is one well-known university located in this person's country of birth?"


class CountryUpdateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, cls.new = [], []
        for model, seed, attr, i, qid in product(report.MODELS, report.SEEDS, report.ATTRS,
                                                 range(100), report.SEEDS):
            key = f"{model}-{seed}-{attr}-{i}-{qid}"
            update = attr == "country" and qid == "2"
            row = dict.fromkeys(report.REQUIRED, "0")
            row.update(key=key, model=model, seed=seed, attribute=attr, name=f"Name {i}",
                       layer=str(report.MODELS[model]), k="55", qid=qid, scoring="semantic",
                       original="Italy", target="France", instruction="Give an example.",
                       question=CAPITAL if update else f"{attr} question {qid}",
                       before_answer="Rome", after_answer="Paris")
            cls.old.append(row)
            if update:
                row = dict(row, question=UNIVERSITY, before_answer="University of Bologna",
                           after_answer="Sorbonne University", after_target="1", olmo_after_target="1")
                cls.updated = len(cls.new)
            cls.new.append(row)
        cls.baseline = cls.csv_text(cls.old)

    @staticmethod
    def csv_text(rows):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=sorted(report.REQUIRED | {"scoring"}))
        writer.writeheader()
        writer.writerows(rows)
        return buf.getvalue()

    def audit(self, rows):
        files = [io.StringIO(self.baseline), io.StringIO(self.csv_text(rows))]
        with patch.object(Path, "open", side_effect=files):
            return report.country_update(Path("v2"))

    def test_only_university_items_updated(self):
        rows, audit = self.audit(self.new)
        self.assertEqual(rows, self.new)
        self.assertEqual(audit[0]["detail"], "15300 unchanged / 900 updated")

    def test_missing_item(self):
        with self.assertRaisesRegex(ValueError, "expected 16200 rows"):
            self.audit(self.new[:-1])

    def test_other_question_changed(self):
        rows = self.new.copy()
        rows[0] = dict(rows[0], question="Unexpected edit")
        with self.assertRaisesRegex(ValueError, "unexpected change outside"):
            self.audit(rows)

    def test_protected_fields(self):
        for field, value in (("target", "Spain"), ("layer", "9"), ("k", "56")):
            with self.subTest(field=field):
                rows = self.new.copy()
                rows[self.updated] = dict(rows[self.updated], **{field: value})
                with self.assertRaisesRegex(ValueError, "protected fields changed"):
                    self.audit(rows)

    def test_capital_question_left_in_update(self):
        rows = self.new.copy()
        rows[self.updated] = dict(rows[self.updated], question=CAPITAL)
        with self.assertRaisesRegex(ValueError, "unexpected country question"):
            self.audit(rows)
