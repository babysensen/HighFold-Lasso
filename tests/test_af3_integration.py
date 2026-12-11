##start##
"""Run in the installed exported AF3 environment; no model weights are loaded."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

try:
    from alphafold3.common import folding_input
    from alphafold3.model import partial_diffusion
    from alphafold3.model.network import diffusion_head
    import haiku as hk
    import jax
    import jax.numpy as jnp
    AVAILABLE = True
except ImportError:
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, 'Install the bundled AF3 environment for integration tests.')
class AF3IntegrationTests(unittest.TestCase):
    def test_input_roundtrip_and_stock_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'reference.cif'
            path.touch()
            data = {'name': 'test', 'dialect': 'alphafold3', 'version': 4,
                    'modelSeeds': [1], 'sequences': [{'protein': {'id': 'A', 'sequence': 'GGGGEGG'}}]}
            stock = folding_input.Input.from_json(json.dumps(data))
            self.assertIsNone(stock.partial_diffusion)
            self.assertNotIn('partialDiffusion', json.loads(stock.to_json()))
            data['partialDiffusion'] = {'referencePath': 'reference.cif', 'startFraction': .74, 'chainId': 'A'}
            parsed = folding_input.Input.from_json(json.dumps(data), Path(tmp) / 'input.json')
            self.assertEqual(parsed.partial_diffusion['referencePath'], str(path))
            roundtrip = folding_input.Input.from_json(parsed.to_json())
            self.assertEqual(roundtrip.partial_diffusion, parsed.partial_diffusion)
            for invalid in (-1, 1, float('nan')):
                data['partialDiffusion']['startFraction'] = invalid
                with self.assertRaises(ValueError):
                    folding_input.Input.from_json(json.dumps(data), Path(tmp) / 'input.json')

    def test_sigma_schedule_and_200_steps(self):
        from hflasso.prepare import sigma_from_fraction
        for fraction in (0, .7, .74, .8, .98):
            np.testing.assert_allclose(float(diffusion_head.noise_schedule(jnp.array(fraction))),
                                       sigma_from_fraction(fraction), rtol=1e-5)
        self.assertEqual(diffusion_head.DiffusionHead.Config().eval.steps, 200)

    def test_sampler_and_pytree_without_weights(self):
        reference = np.arange(24, dtype=np.float32).reshape(2, 4, 3) / 10
        mask = np.ones((2, 4), bool)
        ref_mask = mask.copy()
        ref_mask[-1, -1] = False
        info = partial_diffusion.PartialDiffusionInfo(reference, ref_mask, np.array(.74, np.float32))
        roundtrip = partial_diffusion.PartialDiffusionInfo.from_data_dict(info.as_data_dict())
        np.testing.assert_array_equal(roundtrip.reference_mask, ref_mask)
        self.assertEqual(len(jax.tree_util.tree_leaves(info)), 3)
        batch = SimpleNamespace(predicted_structure_info=SimpleNamespace(atom_mask=jnp.asarray(mask)),
                                partial_diffusion_info=info)
        cfg = diffusion_head.SampleConfig(steps=8, num_samples=2)
        def forward():
            return diffusion_head.sample_projection_free_partial_diffusion(
                lambda x, sigma: x / (1 + sigma), batch, hk.next_rng_key(), cfg)
        transformed = hk.transform(forward)
        parameters = transformed.init(jax.random.PRNGKey(1))
        result = jax.jit(transformed.apply)(parameters, jax.random.PRNGKey(2))
        self.assertEqual(result['atom_positions'].shape, (2, 2, 4, 3))
        self.assertTrue(np.isfinite(result['atom_positions']).all())

    def test_adaptive_retry_and_half_step_with_mock_inference(self):
        from hflasso.prepare import make_cif, prepare
        from hflasso import workflow
        from test_workflow import synthetic_lasso
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'scaffold.cif'
            make_cif(synthetic_lasso(), 'GGGGGGGEGGGG', source)
            prepare(source, root / 'job')
            called = []
            def fake_af3(command, **kwargs):
                del kwargs
                flags = dict(arg[2:].split('=', 1) for arg in command[2:])
                data = json.loads(Path(flags['json_path']).read_text())
                fraction = data['partialDiffusion']['startFraction']
                called.append(fraction)
                self.assertEqual(data['bondedAtomPairs'], [[['A', 1, 'N'], ['A', 8, 'CD']]])
                self.assertNotIn('require_covalent_extension', flags)
                for index in range(3):
                    folder = Path(flags['output_dir']) / 'lasso' / f'seed-1_sample-{index}'
                    folder.mkdir(parents=True)
                    residues = synthetic_lasso()
                    if fraction < .73 or index == 0:
                        residues[7]['atoms']['CD'] = (np.array([20., 0., 0.]), 'C', 80.)
                    make_cif(residues, 'GGGGGGGEGGGG', folder / 'lasso_model.cif')
                    (folder / 'lasso_summary_confidences.json').write_text(json.dumps({'ranking_score': .99 - index / 10}))
                return SimpleNamespace(returncode=0)
            with mock.patch.object(workflow.subprocess, 'run', side_effect=fake_af3):
                selected = workflow.run(root / 'job', model_dir=root,
                                        samples=3, min_success=2, start=.70, end=.78)
            self.assertEqual(called, [.7, .72, .74, .73])
            self.assertEqual(selected['start_fraction'], .73)
            self.assertEqual(selected['sample'], 'seed-1_sample-1')
            self.assertTrue((root / 'job/selected/model.cif').exists())

    def test_unresolved_connectivity_fails_before_subprocess(self):
        from hflasso import workflow
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'input.json').write_text('{}')
            (root / 'preparation.json').write_text('{"connectivity_requires_review": true}')
            with mock.patch.object(workflow.subprocess, 'run') as launch:
                with self.assertRaisesRegex(ValueError, 'Unresolved Cys'):
                    workflow.run(root, model_dir=root)
                launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
##end##
