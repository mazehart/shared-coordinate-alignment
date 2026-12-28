"""CPU-only regression tests for incremental country scoring."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import judge_six as judge


def key(row, time, value):
    return judge.digest(judge.prompt(row, time, value))


class CountryJudgingTest(unittest.TestCase):
    def setUp(self):
        self.old = dict(key='keep', attribute='country', qid='1', question='Language?',
                        original='Italy', target='France', before_answer='Italian', after_answer='French')
        self.new = dict(self.old, key='replace', qid='2', question='River?',
                        before_answer='  ', after_answer='Seine')
        self.retained = {}
        for t in judge.TIMES:
            for v in judge.VALUES:
                score = int((t == 'after') == (v == 'target'))
                self.old[t + '_' + v] = str(score)
                self.old['olmo_' + t + '_' + v] = str(1 - score)
                self.retained[key(self.old, t, v)] = dict(score=score, logits=[1-score, score])

    def prepare(self, resumed=None, name='qwen'):
        protocol = ['mock', judge.JUDGES[name][1]]
        previous = dict(self.retained, obsolete=dict(score=0, logits=None))
        def read(path):
            scores = previous if path.parent == judge.ROOT else resumed
            return json.dumps(dict(protocol=protocol, scores=scores))
        with patch.object(judge.lm, 'path_of', return_value='mock'), \
             patch.object(Path, 'exists', return_value=resumed is not None), \
             patch.object(Path, 'read_text', read):
            _, cache, todo = judge.prepare([self.old, self.new], name, country_update=True)
        return cache['scores'], dict(todo)

    def test_reuse_empty_and_resume(self):
        scores, todo = self.prepare()
        expected = dict(self.retained)
        for v in judge.VALUES:
            expected[key(self.new, 'before', v)] = dict(score=0, logits=None)
        self.assertEqual(scores, expected)
        self.assertEqual(set(todo), {key(self.new, 'after', v) for v in judge.VALUES})
        done = key(self.new, 'after', 'target')
        scores[done] = dict(score=1, logits=[0, 2])
        todo.pop(done)
        self.assertEqual(self.prepare(scores), (scores, todo))

    def test_reject_conflicts(self):
        for conflict in ({key(self.old, 'after', 'target'): dict(score=1, logits=[0, 3])},
                         {key(self.new, 'after', 'target'): dict(score=0, logits=[0, 2])},
                         {key(self.new, 'before', 'target'): dict(score=1, logits=None)}):
            with self.subTest(conflict=conflict), self.assertRaises(ValueError):
                self.prepare(conflict)
        self.old['after_target'] = '0'
        with self.assertRaises(ValueError):
            self.prepare()

    def test_secondary_uses_its_own_columns(self):
        for entry in self.retained.values():
            entry['score'] = 1 - entry['score']
            entry['logits'].reverse()
        scores, _ = self.prepare(name='olmo')
        self.assertEqual({k: scores[k] for k in self.retained}, self.retained)
