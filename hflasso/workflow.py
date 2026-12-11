##start##
"""Native-free success-first selection and optional lower-noise retries."""

import csv
from decimal import Decimal
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .geometry import evaluate
from .prepare import read_chain, sigma_from_fraction


def write_csv(path, rows):
    if not rows:
        raise ValueError('No sample records to write.')
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def assess_outputs(output_root, manifest, start_fraction):
    rows = []
    expected_names = [r['name'] for r in manifest['residue_mapping']]
    for folder in sorted(Path(output_root).rglob('seed-*_sample-*')):
        if not folder.is_dir():
            continue
        models = sorted(folder.glob('*_model.cif'))
        summaries = sorted(folder.glob('*_summary_confidences.json'))
        row = {'sample': folder.name, 'start_fraction': start_fraction,
               'initial_sigma_A': sigma_from_fraction(start_fraction),
               'structure': str(models[0].resolve()) if len(models) == 1 else '',
               'confidence_file': str(summaries[0].resolve()) if len(summaries) == 1 else '',
               'strict_threading': False, 'isopeptide_distance_A': None,
               'success': False, 'ranking_score': None, 'ptm': None, 'iptm': None,
               'crossing_segments': '', 'error': ''}
        try:
            if len(models) != 1 or len(summaries) != 1:
                raise ValueError('Expected exactly one model and one confidence summary per sample.')
            residues = read_chain(models[0], 'A')
            if [r['name'] for r in residues] != expected_names:
                raise ValueError('Output residue identity/order differs from the scaffold.')
            metrics = evaluate(residues, manifest['ring_length'], manifest['loop_length'])
            confidence = json.loads(summaries[0].read_text())
            score = float(confidence['ranking_score'])
            if not math.isfinite(score):
                raise ValueError('Non-finite ranking_score.')
            row.update(metrics, ranking_score=score, ptm=confidence.get('ptm'), iptm=confidence.get('iptm'))
            row['crossing_segments'] = ';'.join(f'{a}-{b}' for a, b in metrics['crossing_segments'])
        except (ValueError, KeyError, OSError) as exc:
            row['error'] = str(exc)
            row['success'] = False
        rows.append(row)
    if not rows:
        raise ValueError(f'No AF3 per-sample outputs found in {output_root}.')
    return rows


def choose_success(rows):
    valid = [r for r in rows if r['success'] and not r['error']]
    return max(valid, key=lambda r: (r['ranking_score'], -r['isopeptide_distance_A'], r['sample'])) if valid else None


def save_selected(row, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copy2(row['structure'], destination / 'model.cif')
    shutil.copy2(row['confidence_file'], destination / 'summary_confidences.json')
    (destination / 'selection.json').write_text(json.dumps(
        dict(row, rule='threading AND iso<4 A; then highest ranking_score'), indent=2) + '\n')


def retry_schedule(start, end, step):
    start, end, step = map(lambda x: Decimal(str(x)), (start, end, step))
    if not Decimal(0) <= start <= end < Decimal(1) or step <= 0:
        raise ValueError('Require 0 <= start <= max < 1 and a positive step.')
    values = []
    while start <= end:
        values.append(float(start))
        start += step
    return values


def run(prepared_dir, *, model_dir, samples=5, start=0.70,
        end=0.98, step=0.02, min_success=2, single_level=False, flash='triton'):
    if samples < 1 or not 1 <= min_success <= samples:
        raise ValueError('Require samples >= min-success >= 1.')
    # Use the bundled AF3 package for the low-noise sampler.
    try:
        from alphafold3.model.network import diffusion_head
    except ImportError as exc:
        raise RuntimeError('Install the bundled alphafold3 package in a dedicated AF3 environment first.') from exc
    if not hasattr(diffusion_head, 'sample_projection_free_partial_diffusion'):
        raise RuntimeError('Installed alphafold3 is not the exported low-noise implementation.')
    root = Path(prepared_dir).resolve()
    base = json.loads((root / 'input.json').read_text())
    manifest = json.loads((root / 'preparation.json').read_text())
    if manifest.get('connectivity_requires_review'):
        raise ValueError('Unresolved Cys connectivity: provide metadata.disulfides '
                         '(use [] only when confirmed absent). No inference started.')
    levels = [start] if single_level else retry_schedule(start, end, step)
    runner = Path(__file__).resolve().parents[1] / 'alphafold3' / 'run_alphafold.py'
    history = []
    attempts = []

    def execute(fraction):
        level = root / 'levels' / f's{fraction:.4f}'
        level.mkdir(parents=True, exist_ok=False)
        data = json.loads(json.dumps(base))
        data['partialDiffusion'].update(referencePath=str(root / 'scaffold.cif'), startFraction=fraction)
        data['sequences'][0]['protein']['templates'][0]['mmcifPath'] = str(root / 'scaffold.cif')
        input_path = level / 'input.json'
        input_path.write_text(json.dumps(data, indent=2) + '\n')
        command = [sys.executable, str(runner), f'--json_path={input_path}',
                   f'--output_dir={level / "raw"}', f'--model_dir={Path(model_dir).resolve()}',
                   '--run_data_pipeline=false', f'--num_diffusion_samples={samples}',
                   f'--flash_attention_implementation={flash}']
        (level / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
        t0 = time.monotonic()
        with (level / 'inference.log').open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            attempts.append({'start_fraction': fraction, 'status': 'inference_failed',
                             'returncode': result.returncode, 'seconds': time.monotonic() - t0})
            (root / 'attempts.json').write_text(json.dumps(attempts, indent=2) + '\n')
            raise RuntimeError(f'AF3 failed; see {level / "inference.log"}. No parameter change/retry.')
        rows = assess_outputs(level / 'raw', manifest, fraction)
        write_csv(level / 'samples.csv', rows)
        history.extend(rows)
        write_csv(root / 'all_samples.csv', history)
        errors = [r['error'] for r in rows if r['error']]
        expected_n = samples * len(base['modelSeeds'])
        attempts.append({'start_fraction': fraction, 'initial_sigma_A': sigma_from_fraction(fraction),
                         'status': 'evaluation_failed' if errors or len(rows) != expected_n else 'complete',
                         'n_samples': len(rows), 'n_success': sum(r['success'] for r in rows),
                         'seconds': time.monotonic() - t0})
        (root / 'attempts.json').write_text(json.dumps(attempts, indent=2) + '\n')
        if errors or len(rows) != expected_n:
            raise RuntimeError(f'Incomplete/invalid sample evaluation: {errors}; inspect samples.csv.')
        return rows

    selected = None
    for index, fraction in enumerate(levels):
        rows = execute(fraction)
        if sum(r['success'] for r in rows) >= min_success:
            selected = choose_success(rows)
            # Match the original adaptive controller's optional half-step check.
            if not single_level and index > 0:
                midpoint = round((levels[index - 1] + fraction) / 2, 6)
                finer = execute(midpoint)
                if sum(r['success'] for r in finer) >= min_success:
                    selected = choose_success(finer)
            break
    status = {'selected': selected is not None, 'n_attempts': len(attempts),
              'success_definition': 'CA plane/polygon threading AND iso distance <4 A'}
    (root / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
    if selected is None:
        raise RuntimeError('No level met min-success; all raw samples retained, no final model exported.')
    save_selected(selected, root / 'selected')
    return selected
##end##
