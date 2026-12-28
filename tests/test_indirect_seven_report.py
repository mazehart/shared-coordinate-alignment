"""CPU-only checks of both judges, including the packaged anonymous counts."""
import json
import unittest
from itertools import product

from common.paths import CONFIG
from tools import indirect_seven_report as report


class SevenReportTest(unittest.TestCase):
    def test_experiment_config(self):
        config = json.loads((CONFIG / 'experiment.json').read_text(encoding='utf-8'))
        protocol = config['indirect']
        self.assertEqual(protocol['attributes'], config['attributes'])
        self.assertEqual(tuple(protocol['attributes']), report.ATTRS)
        self.assertEqual(tuple(map(str, config['seeds'])), report.SEEDS)
        self.assertEqual(protocol['questions_per_attribute'], len(report.QIDS))
        self.assertEqual(protocol['gender_task'], 'pronouns')
        self.assertEqual([protocol[k].split('/')[-1] for k in ('judge', 'second_judge')],
                         list(report.JUDGES))

    def test_public_counts(self):
        rows = list(report.read(report.OUTPUT))
        keys = ('model', 'attribute', 'seed', 'judge')
        expected = set(product(report.MODELS, report.ATTRS, report.SEEDS, report.JUDGES))
        self.assertEqual(len(rows), 126)
        self.assertEqual({tuple(r[k] for k in keys) for r in rows}, expected)
        for row in rows:
            counts = {'n': 300, **{s: int(row[s + '_hits']) for s in report.SCORES}}
            metrics = report.metrics(counts)
            self.assertEqual(set(row), set(keys) | set(metrics))
            for k, value in metrics.items():
                self.assertAlmostEqual(float(row[k]), value)
        for judge, totals in [('Qwen3.6-27B', [11076, 4761, 1196, 10803]),
                              ('Olmo-3-7B-Instruct', [12471, 6861, 3506, 12537])]:
            self.assertEqual([sum(int(r[s + '_hits']) for r in rows if r['judge'] == judge)
                              for s in report.SCORES], totals)

    def test_invalid_records(self):
        row = dict(key='private', model='llama-8b', attribute='gender', seed='0', qid='0')
        row.update({p + f: '0' for p in report.JUDGES.values() for f in report.SCORES})
        with self.assertRaisesRegex(ValueError, 'duplicate key'):
            report.aggregate([row, row])
        with self.assertRaisesRegex(ValueError, 'binary score'):
            report.aggregate([dict(row, olmo_after_target='')])
        with self.assertRaisesRegex(ValueError, '100 pairs'):
            report.aggregate([row])

    def test_summary_mismatch(self):
        row = dict(qid='all', judge='Qwen3.6-27B', after_target_pct='0')
        with self.assertRaisesRegex(ValueError, 'Inconsistent'):
            report.verify([row], {(row['judge'],): {'after_target_pct': 50}}, ('judge',))


if __name__ == '__main__':
    unittest.main()
