import unittest, subprocess, sys, tempfile, os, json
from pathlib import Path
from sca.layout import WIDTHS, CONFIG

class PackageTest(unittest.TestCase):
    def test_manifest(self):
        entries=json.loads((CONFIG/'commands.json').read_text())
        root=CONFIG.parent.parent
        for entry in entries.values():
            self.assertTrue((root/Path(*entry['module'].split('.')).with_suffix('.py')).is_file())
        self.assertTrue(WIDTHS.is_file())
    def test_cli_from_unrelated_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            result=subprocess.run([sys.executable,'-m','sca','--list'],cwd=directory,
                env=dict(os.environ,PYTHONPATH=str(CONFIG.parent.parent)),capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            for name in ('compose-roles','interference','indirect-qa','ravel-mdas','coordinate-controls'):
                self.assertIn(name,result.stdout)
    def test_data_path_is_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            result=subprocess.run([sys.executable,'-c','from sca.layout import artifact; print(artifact("example"))'],
                env=dict(os.environ,SCA_DATA_ROOT=directory,PYTHONPATH=str(CONFIG.parent.parent)),
                capture_output=True,text=True,check=True)
            self.assertEqual(Path(result.stdout.strip()),Path(directory).resolve()/'runs/example')
