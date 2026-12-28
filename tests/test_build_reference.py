"""Exercise the reference-list CLI without model dependencies."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from preprocessing.build_reference import ATTRS


class ReferenceTest(unittest.TestCase):
    def build(self, pairs, *flags):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            order, answers, out = (root/f'{name}.json' for name in ('order','answers','list'))
            order.write_text(json.dumps({'order':{'25':['A','B']}}))
            data = {name:{a:pair for a in ATTRS} for name,pair in pairs.items()}
            facts = {a:dict(wordings=['first','second'],how='brief') for a in ATTRS}
            answers.write_text(json.dumps(dict(answers=data,facts=facts)))
            subprocess.run([sys.executable,'-B','-m','preprocessing.build_reference',str(order),
                            str(answers),'--layer','25','--n','2','--out',str(out),*flags],
                           cwd=Path(__file__).resolve().parents[1],check=True,capture_output=True)
            return json.loads(out.read_text())

    def test_default_is_case_sensitive(self):
        result = self.build({'A':['Male','male'], 'B':['Male.','Male']})
        self.assertEqual([p['answers']['gender'] for p in result['people']], [None,'Male'])
        self.assertEqual(result['attrs']['gender']['values'], [])

    def test_both_wordings_and_all_names_determine_spelling(self):
        result = self.build({'A':['Male','male'], 'B':['Male','male'],
                             'C':['other','male']}, '--fold-case')
        self.assertEqual([p['answers']['gender'] for p in result['people']], ['male','male'])
        self.assertEqual(result['attrs']['gender']['values'], ['male'])

    def test_only_agreeing_references_count_and_ties_keep_first_spelling(self):
        result = self.build({'A':['Male','male'], 'B':['X','Y'],
                             'C':['male','Male']}, '--fold-case')
        self.assertEqual([p['answers']['gender'] for p in result['people']], ['Male',None])
        self.assertEqual(result['attrs']['gender']['values'], [])
