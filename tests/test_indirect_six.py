"""CPU-only checks of indirect-question assignment and scoring, without caches."""
import csv
import io
import json
import unittest
from collections import Counter
from itertools import product
from unittest.mock import patch

from experiments import indirect_six as generation
from experiments import judge_six as judge
from experiments.indirect_plan import targets
from tools import indirect_six_report as report


class IndirectScoringTest(unittest.TestCase):
    def test_blind_prompt_depends_only_on_scored_value_question_and_response(self):
        for attr in report.ATTRS:
            row = dict(attribute=attr, target="Label A", original="Label B",
                       question="Give an example?", before_answer="Example α", after_answer="Example β",
                       name="Hidden name", model="Hidden model", seed="2", key="Hidden key")
            swapped = dict(row, original=row["target"], target=row["original"],
                           before_answer=row["after_answer"], after_answer=row["before_answer"],
                           name="Different name", model="Different model", seed="0", key="Other")
            prompts = set()
            for time, opposite in (("before", "after"), ("after", "before")):
                for value, other in (("target", "original"), ("original", "target")):
                    with self.subTest(attr=attr, time=time, value=value):
                        text = judge.prompt(row, time, value)
                        self.assertEqual(text, judge.prompt(swapped, opposite, other))
                        rubric = judge.rubric(attr)
                        self.assertTrue(text.startswith(rubric))
                        self.assertEqual(json.loads(text[len(rubric):]), {
                            "attribute": attr, "target": row[value], "question": row["question"],
                            "answer": row[time + "_answer"]})
                        prompts.add(text)
            self.assertEqual(len(prompts), 4)

    def test_switch_requires_exclusive_matches_in_both_conditions(self):
        # Exhaust all ordered pairs of original-only, target-only, both and neither.
        states = {"original": (0, 1), "target": (1, 0), "both": (1, 1), "neither": (0, 0)}
        for before, after in product(states, repeat=2):
            bt, bo = states[before]
            at, ao = states[after]
            row = dict(before_target=bt, before_original=bo, after_target=at, after_original=ao)
            with self.subTest(before=before, after=after):
                got = report.metrics([row], "")
                self.assertEqual(got["switch_hits"], int((before, after) == ("original", "target")))
                self.assertEqual(got["before_both_hits"], int(before == "both"))
                self.assertEqual(got["after_both_hits"], int(after == "both"))
                self.assertEqual(got["before_preference_pp"], 100 * (bt - bo))
                self.assertEqual(got["after_preference_pp"], 100 * (at - ao))

    def test_all_trials_in_denominator_and_judges_separate(self):
        rows = []
        for bt, at, bo, ao in [(0, 1, 1, 0), (1, 1, 1, 1), (0, 0, 0, 0), (0, 1, 0, 1)]:
            rows.append(dict(before_target=bt, after_target=at, before_original=bo, after_original=ao,
                             olmo_before_target=1, olmo_after_target=0,
                             olmo_before_original=0, olmo_after_original=1))
        m = report.metrics(rows, "")
        self.assertEqual(m["n"], 4)
        self.assertEqual(m["switch_pct"], 25)
        self.assertEqual(m["after_target_pct"], 75)
        self.assertEqual(m["after_target_only_pct"], 25)
        self.assertEqual(m["after_both_pct"], 50)
        self.assertEqual(m["target_gain_pp"], 50)
        self.assertEqual(m["original_gain_pp"], 0)
        self.assertEqual(m["preference_gain_pp"], 50)
        self.assertEqual(m["bidirectional_gain_pp"], 25)
        other = report.metrics(rows, "olmo_")
        self.assertEqual(other["switch_pct"], 0)
        self.assertEqual(other["preference_gain_pp"], -200)

    def test_macro_averages_six_semantic_tasks_for_each_judge(self):
        rows = []
        for i, a in enumerate(report.ATTRS):
            row = dict(model="example", attribute=a, name="name", seed="0")
            for prefix in report.JUDGES:
                row.update({prefix + key: int(key == "after_target" and i == 0) for key in report.FIELDS})
            rows.append(row)
        summary = report.summarize(rows, macro=True)
        macro = [r for r in summary if r["attribute"] == "macro6"]
        self.assertEqual(len(macro), 2)
        for r in macro:
            self.assertEqual(r["n"], 6)
            self.assertAlmostEqual(r["after_target_pct"], 100 / 6, places=5)
        self.assertEqual({r["judge"] for r in macro}, set(report.JUDGES.values()))
        self.assertEqual({r["attribute"] for r in summary},
                         {"city", "country", "occupation", "continent", "industry", "domain", "macro6"})
        self.assertEqual(len(summary), 14)


class GenerationTest(unittest.TestCase):
    def test_three_new_tasks_across_three_draws(self):
        self.assertEqual(generation.ATTRS, ("continent", "industry", "domain"))
        self.assertEqual(generation.ROOT.name, "indirect_six_v1")
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(generation.FIELDS)
        with generation.WIDTHS.open() as f:
            for spec in csv.DictReader(f):
                model, seed, attr = (spec[field] for field in ("model", "seed", "attribute"))
                if attr not in generation.ATTRS:
                    continue
                for i, qid in product(range(100), range(3)):
                    key = f"{model}-{seed}-{attr}-{i}-{qid}"
                    writer.writerow([key, model, seed, generation.LAYERS[model], spec["k_selected"],
                                     f"name {i}", "source", "target", attr, qid, f"Q{qid}", "Give one."])
        # Only the generated plan is virtual. Read the actual frozen width file.
        with patch.object(generation, "ROOT") as root:
            (root / "plan.csv").open.return_value = io.StringIO(buf.getvalue())
            plans = generation.read_plan()
        self.assertEqual(set(plans), {"llama-8b", "qwen3-8b", "glm4-9b"})
        for rows in plans.values():
            self.assertEqual(len(rows), 2700)
            self.assertEqual(Counter((r["attribute"], r["seed"], r["qid"]) for r in rows),
                             {cell: 100 for cell in product(generation.ATTRS, "012", "012")})


class AssignmentTest(unittest.TestCase):
    def test_balanced_reproducible_targets(self):
        for attr, count in (("continent", 6), ("domain", 7), ("industry", 21)):
            values = [f"value{i}" for i in range(count)]
            original = [values[i % count] for i in range(100)]
            assignments = set()
            for seed in range(3):
                result = targets(original, values, seed, attr)
                self.assertEqual(result, targets(original, values, seed, attr))
                self.assertEqual(len(result), len(original))
                self.assertTrue(all(x != y for x, y in zip(original, result)))
                self.assertEqual(set(result), set(values))
                low, extra = divmod(100, count)
                self.assertEqual(sorted(Counter(result).values()),
                                 [low] * (count - extra) + [low + 1] * extra)
                assignments.add(tuple(result))
            self.assertEqual(len(assignments), 3)

    def test_infeasible_quota_does_not_fall_back_to_self_matches(self):
        with self.assertRaises(ValueError):
            targets(["A"] * 9, ["A", "B", "C"], 0, "domain")


if __name__ == "__main__":
    unittest.main()
