##start##
"""Lightweight tests; synthetic coordinates only, no weights or model inference."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from Bio.PDB import MMCIFIO, PDBIO, MMCIFParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from hflasso.geometry import evaluate
from hflasso.prepare import make_cif, prepare, read_chain, sigma_from_fraction
from hflasso.workflow import assess_outputs, choose_success, retry_schedule


def synthetic_lasso():
    ring = np.array([[3 * np.cos(t), 3 * np.sin(t), 0]
                     for t in np.arange(8) * np.pi / 4])
    ca = np.concatenate((ring, [[4, 0, 3], [0, 0, 2], [0, 0, -2], [4, 0, -3]]))
    residues = []
    for i, pos in enumerate(ca, 1):
        atoms = {a: (pos + offset, element, 80.0) for a, offset, element in [
            ('N', [-0.5, 0, 0], 'N'), ('CA', [0, 0, 0], 'C'),
            ('C', [0.5, 0, 0], 'C'), ('O', [0.5, 1, 0], 'O')]}
        residues.append({'name': 'GLU' if i == 8 else 'GLY', 'atoms': atoms})
    residues[7]['atoms']['CD'] = (residues[0]['atoms']['N'][0] + [0, 0, 1.5], 'C', 80.0)
    return residues


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source.cif'
        make_cif(synthetic_lasso(), 'GGGGGGGEGGGG', self.source)

    def test_single_scaffold_for_both_inputs(self):
        data, meta = prepare(self.source, self.root / 'prepared')
        self.assertEqual(data['sequences'][0]['protein']['templates'][0]['mmcifPath'],
                         data['partialDiffusion']['referencePath'])
        self.assertEqual((meta['ring_length'], meta['loop_length']), (8, 2))
        self.assertTrue(meta['initial_screen']['success'])
        np.testing.assert_allclose(read_chain(self.source)[0]['atoms']['CA'][0],
                                   read_chain(self.root / 'prepared/scaffold.cif')[0]['atoms']['CA'][0])

    def test_no_overwrite(self):
        prepare(self.source, self.root / 'prepared')
        with self.assertRaisesRegex(ValueError, 'new or empty'):
            prepare(self.source, self.root / 'prepared')

    def test_explicit_regions_define_bond_and_screen_not_reference_mask(self):
        data, meta = prepare(self.source, self.root / 'explicit',
                             metadata={'ring_length': 8, 'loop_length': 2})
        self.assertIn([['A', 1, 'N'], ['A', 8, 'CD']], data['bondedAtomPairs'])
        self.assertEqual((meta['ring_length'], meta['loop_length']), (8, 2))
        self.assertEqual(len(read_chain(self.root / 'explicit/scaffold.cif')), 12)
        self.assertNotIn('ring_length', data['partialDiffusion'])
        with self.assertRaisesRegex(ValueError, 'fails threading'):
            prepare(self.source, self.root / 'wrong_loop',
                    metadata={'ring_length': 8, 'loop_length': 3})
        with self.assertRaisesRegex(ValueError, 'isopeptide endpoint'):
            prepare(self.source, self.root / 'wrong_ring',
                    metadata={'ring_length': 7, 'loop_length': 2})

    def test_fraction_mapping(self):
        self.assertAlmostEqual(sigma_from_fraction(0), 2560, places=6)
        self.assertAlmostEqual(sigma_from_fraction(0.74), 2.781421, places=4)
        self.assertLess(sigma_from_fraction(0.8), sigma_from_fraction(0.7))
        for value in (-0.1, 1, float('nan')):
            with self.assertRaises(ValueError):
                sigma_from_fraction(value)
        self.assertEqual(retry_schedule(.7, .76, .02), [.7, .72, .74, .76])

    def test_modified_residue_retained(self):
        residues = synthetic_lasso()
        residues[-1]['name'] = 'DTR'
        make_cif(residues, 'GGGGGGGEGGGW', self.source)
        data, meta = prepare(self.source, self.root / 'prepared')
        self.assertEqual(data['sequences'][0]['protein']['modifications'],
                         [{'ptmType': 'DTR', 'ptmPosition': 12}])
        self.assertEqual(read_chain(self.root / 'prepared/scaffold.cif')[-1]['name'], 'DTR')

    def test_unknown_modified_residue_rejected(self):
        residues = synthetic_lasso()
        residues[-1]['name'] = 'ZZZ'
        make_cif(residues, 'GGGGGGGEGGGG', self.source)
        with self.assertRaisesRegex(ValueError, 'Unknown parent'):
            prepare(self.source, self.root / 'prepared')

    def test_threading_and_distance_are_both_required(self):
        residues = synthetic_lasso()
        self.assertTrue(evaluate(residues, 8, 2)['success'])
        residues[7]['atoms']['CD'] = (residues[0]['atoms']['N'][0] + [0, 0, 4.0], 'C', 80)
        self.assertFalse(evaluate(residues, 8, 2)['success'])
        residues[7]['atoms']['CD'] = (residues[0]['atoms']['N'][0] + [0, 0, 1.5], 'C', 80)
        for i in (9, 10):
            residues[i]['atoms']['CA'] = (np.array([12, 0, (-1)**i * 2]), 'C', 80)
        self.assertFalse(evaluate(residues, 8, 2)['success'])

    def test_success_first_not_raw_rank1(self):
        rows = [{'success': False, 'ranking_score': .99, 'error': '', 'sample': 'a', 'isopeptide_distance_A': 1.4},
                {'success': True, 'ranking_score': .8, 'error': '', 'sample': 'b', 'isopeptide_distance_A': 2.5},
                {'success': True, 'ranking_score': .7, 'error': '', 'sample': 'c', 'isopeptide_distance_A': 1.4}]
        self.assertEqual(choose_success(rows)['sample'], 'b')
        self.assertIsNone(choose_success(rows[:1]))

    def test_assessment_reads_all_samples(self):
        _, meta = prepare(self.source, self.root / 'prepared')
        for index in range(2):
            folder = self.root / 'raw' / f'seed-1_sample-{index}'
            folder.mkdir(parents=True)
            (folder / 'lasso_model.cif').write_bytes(self.source.read_bytes())
            (folder / 'lasso_summary_confidences.json').write_text(json.dumps({'ranking_score': .8 + index / 10}))
        rows = assess_outputs(self.root / 'raw', meta, .74)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r['success'] for r in rows))
        self.assertEqual(choose_success(rows)['sample'], 'seed-1_sample-1')

    def test_invalid_metadata_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unknown metadata'):
            prepare(self.source, self.root / 'prepared', metadata={'ring': 8})
        with self.assertRaisesRegex(ValueError, 'disulfide'):
            prepare(self.source, self.root / 'prepared', metadata={'disulfides': [[1, 2]]})

    def test_stretched_ss_record_is_retained(self):
        residues = synthetic_lasso()
        for index in (1, 10):
            residues[index]['name'] = 'CYS'
            residues[index]['atoms']['SG'] = (np.array([index * 3., 0, 1]), 'S', 80.)
        make_cif(residues, 'GCGGGGGEGGCG', self.source)
        cif = MMCIF2Dict(str(self.source))
        cif.update({'_struct_conn.id': ['ss1'], '_struct_conn.conn_type_id': ['disulf'],
                    '_struct_conn.ptnr1_auth_asym_id': ['A'], '_struct_conn.ptnr1_auth_seq_id': ['2'],
                    '_struct_conn.ptnr2_auth_asym_id': ['A'], '_struct_conn.ptnr2_auth_seq_id': ['11']})
        writer = MMCIFIO()
        writer.set_dict(cif)
        writer.save(str(self.source))
        data, meta = prepare(self.source, self.root / 'prepared')
        self.assertIn([['A', 2, 'SG'], ['A', 11, 'SG']], data['bondedAtomPairs'])
        self.assertEqual(meta['disulfide_source'], 'structure_records')
        self.assertFalse(meta['connectivity_requires_review'])
        pdb_path = self.root / 'input.pdb'
        pdb = PDBIO()
        pdb.set_structure(MMCIFParser(QUIET=True).get_structure('test', self.source))
        pdb.save(str(pdb_path))
        record = list(' ' * 80)
        record[:6] = 'SSBOND'
        record[15] = record[29] = 'A'
        record[17:21] = '   2'
        record[31:35] = '  11'
        pdb_path.write_text(''.join(record) + '\n' + pdb_path.read_text())
        data, _ = prepare(pdb_path, self.root / 'prepared_pdb')
        self.assertIn([['A', 2, 'SG'], ['A', 11, 'SG']], data['bondedAtomPairs'])


if __name__ == '__main__':
    unittest.main()
##end##
