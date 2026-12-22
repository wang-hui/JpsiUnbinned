"""Fast tests for bin selection, clean runs and failure handling. No ROOT needed."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from publish import IMAGES, publish
from workflow import discover, interval, run_path, SOURCES


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for rapidity in ('1.2_1.5', '1.5_1.8', '1.8_2.1'):
            for pt in ('10.0_10.5', '95.0_120.0', '9.0_10.0'):
                self.add_file(rapidity, pt)

    def add_file(self, rapidity, pt):
        name = f'Merged_Jpsi_Skimmed_2022_rapidity{rapidity}_pT{pt}.root'
        (self.folder/name).write_bytes(b'placeholder')

    def test_numeric_order_and_filter(self):
        self.assertEqual(len(discover(self.folder)), 9)
        jobs = discover(self.folder, '1.50_1.8', ['95_120', '9_10'])
        self.assertEqual([job['key'] for job in jobs], ['9.0_10.0', '95.0_120.0'])
        self.assertEqual({job['rapidity'] for job in jobs}, {'1.5_1.8'})

    def test_bad_inputs(self):
        for value in ('1.5-1.8', '2_2', '2.1_1.8'):
            with self.assertRaises(ValueError):
                interval(value)
        with self.assertRaises(ValueError):
            run_path('../old')
        with self.assertRaises(ValueError):
            discover(self.folder, '1.2_1.5', ['10_10.5', '90_95'])
        self.add_file('1.2_1.5', '10_10.5')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            discover(self.folder)

    def test_partial_report(self):
        jobs = discover(self.folder, '1.8_2.1')
        manifest = dict(rapidity='1.8_2.1', jobs={job['key']:job for job in jobs})
        (self.folder/'manifest.json').write_text(json.dumps(manifest))
        code = self.folder/'code'
        code.mkdir()
        (code/'review.template.html').write_text('<main>@@Y@@ @@ROWS@@ @@PICS@@</main>')
        job = jobs[0]
        folder = self.folder/'bins'/job['key']
        folder.mkdir(parents=True)
        (folder/'state.json').write_text('{"state":"complete"}')
        row = dict(pt=job['key'], selected=5, nll=1.0)
        record = dict(input=job, result=dict(good=True, nll=1.0))
        (folder/'metrics.json').write_text(json.dumps(row))
        (folder/'fit.json').write_text(json.dumps(record))
        for name in IMAGES:
            (folder/(name+'.png')).write_bytes(b'\x89PNG')
        with redirect_stdout(StringIO()):
            with self.assertRaises(SystemExit):
                publish(self.folder)
            publish(self.folder, partial=True)
        self.assertFalse((self.folder/'yields.csv').exists())
        html = (self.folder/'partial/review.html').read_text()
        self.assertIn('Partial report', html)
        self.assertIn('1.8 &lt; |y| &lt; 2.1', html)
        self.assertIn('95.0_120.0', html)

    def test_source_inventory(self):
        for name in SOURCES:
            self.assertTrue(Path(__file__).with_name(name).is_file(), name)


if __name__ == '__main__':
    unittest.main()
