"""Fast tests for bin selection, clean runs and failure handling. No ROOT needed."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from argparse import Namespace
from models import ALL, SCHEMA, NOMINAL, identical_s4
from publish import publish, shifts, envelope, merge_inputs
from workflow import plan, PT_EDGES, Y_EDGES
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

    def test_full_grid(self):
        original = self.folder
        self.folder = original/'grid'
        self.folder.mkdir()
        for y1,y2 in zip(Y_EDGES,Y_EDGES[1:]):
            for p1,p2 in zip(PT_EDGES,PT_EDGES[1:]):
                self.add_file(f'{y1}_{y2}',f'{p1}_{p2}')
        args = Namespace(data=self.folder,pt=None,rapidity=None,cpus=None,models=['all'],
                         expect=238,full_grid=True)
        with redirect_stdout(StringIO()):
            spec = plan(args)
        self.assertEqual(len(spec['jobs']),2142)
        self.assertEqual(len(spec['aliases']),238)
        self.assertTrue(all(target in spec['jobs'] for target in spec['aliases'].values()))
        self.assertEqual(identical_s4(35),'S4b')
        self.assertEqual(identical_s4(37),'S4a')
        args.models = ['S2']
        with redirect_stdout(StringIO()):
            self.assertEqual(len(plan(args)['jobs']),238)
        self.add_file('2.1_2.4','10_10.5')
        args.expect=None
        with self.assertRaisesRegex(ValueError,'Grid mismatch'):
            plan(args)

    def test_shifts_and_missing(self):
        group = {m:dict(prompt=100,nonprompt=100,inclusive=200,nll=0,
                        nonprompt_fraction=.5,event_digest='abc',state='complete',
                        selected=210,alias=False,source_key=m) for m in ALL}
        group['R6'].update(prompt=103,nonprompt=97,nonprompt_fraction=.485)
        group['S2'].update(prompt=96,nonprompt=104,nonprompt_fraction=.52)
        shifts(group)
        self.assertAlmostEqual(envelope(group,'prompt')['raw_total_pct'],5)
        self.assertAlmostEqual(envelope(group,'inclusive')['raw_total_pct'],0)
        group['S2']['event_digest']='xyz'
        with self.assertRaisesRegex(ValueError,'differ'):
            shifts(group)
        del group['S2']
        self.assertIsNone(envelope(group,'prompt')['raw_total_pct'])

    def test_partial_and_replacement(self):
        def create(name,models,pt='95.0_120.0'):
            run = self.folder/name
            run.mkdir()
            jobs = {m:dict(key=m,pt=pt,pt_min=95.,pt_max=120.,model=m,rapidity='1.8_2.1')
                    for m in models}
            manifest = dict(schema=SCHEMA, nominal=NOMINAL,jobs=jobs,aliases={})
            (run/'manifest.json').write_text(json.dumps(manifest))
            return run
        base = create('base',['S1c','S2'])
        two = create('two',['S2'])
        wrong = create('wrong',['S2'],'60_75')
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            merge_inputs([base,two],{})
        with self.assertRaisesRegex(ValueError,'same bins'):
            merge_inputs([base],{'S2':wrong})
        entries = merge_inputs([base],{'S2':two})
        self.assertEqual(entries['1.8_2.1','95.0_120.0','S2'][0],two)
        with self.assertRaisesRegex(ValueError,'missing or failed'):
            publish(base)
        with redirect_stdout(StringIO()):
            publish(base,True)
        self.assertTrue((base/'partial/review.html').exists())
        self.assertFalse((base/'yields.csv').exists())
        self.assertEqual(len(json.loads((base/'partial/incomplete.json').read_text())),2)

    def test_source_inventory(self):
        for name in SOURCES:
            self.assertTrue(Path(__file__).with_name(name).is_file(), name)


if __name__ == '__main__':
    unittest.main()
