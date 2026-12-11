#!/usr/bin/env python3
##start##
"""Prepare/run one lasso scaffold, or select an already generated AF3 result."""

import argparse
import json
from pathlib import Path

from hflasso.prepare import prepare
from hflasso.workflow import assess_outputs, choose_success, run, save_selected, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('prepare', 'run'):
        p = sub.add_parser(command)
        p.add_argument('--scaffold', required=True, type=Path, help='One legal lasso PDB/mmCIF, used for BOTH inputs.')
        p.add_argument('--output', required=True, type=Path)
        p.add_argument('--chain', help='Required only for a multi-chain input.')
        p.add_argument('--model', type=int, default=1, help='1-based model number; default first model.')
        p.add_argument('--metadata', type=Path, help='Optional explicit ring/loop/bonds/CCD metadata; see example.')
        p.add_argument('--start-fraction', type=float, default=0.70, help='Schedule position, not noise amplitude. Larger = LESS noise.')
        p.add_argument('--seed', type=int, default=1)
        if command == 'run':
            p.add_argument('--model-dir', required=True, type=Path)
            p.add_argument('--samples', type=int, default=5)
            p.add_argument('--min-success', type=int, default=2)
            p.add_argument('--max-start-fraction', type=float, default=0.98)
            p.add_argument('--fraction-step', type=float, default=0.02)
            p.add_argument('--single-level', action='store_true')
            p.add_argument('--flash', choices=['triton', 'cudnn', 'xla'], default='triton')
    p = sub.add_parser('select')
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--raw-output', type=Path, required=True)
    p.add_argument('--start-fraction', type=float, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == 'select':
            manifest = json.loads((args.prepared / 'preparation.json').read_text())
            if args.output.exists():
                raise ValueError('Selection output must be a new directory.')
            rows = assess_outputs(args.raw_output, manifest, args.start_fraction)
            args.output.mkdir(parents=True)
            write_csv(args.output / 'samples.csv', rows)
            if any(r['error'] for r in rows):
                raise ValueError('Evaluation errors recorded in samples.csv; no silent exclusion.')
            selected = choose_success(rows)
            if selected is None:
                raise ValueError('No success; no final model exported.')
            save_selected(selected, args.output / 'selected')
            print(json.dumps(selected, indent=2))
            return
        metadata = json.loads(args.metadata.read_text()) if args.metadata else {}
        if metadata.get('userCCDPath'):
            metadata['userCCDPath'] = str((args.metadata.parent / metadata['userCCDPath']).resolve())
        _, manifest = prepare(args.scaffold, args.output, chain=args.chain, model_index=args.model,
                              metadata=metadata, start_fraction=args.start_fraction, seeds=(args.seed,))
        print(f'Prepared: {args.output.resolve()}')
        print(f"Sequence: {manifest['sequence']}; ring={manifest['ring_length']}; loop={manifest['loop_length']}")
        print(f"start_fraction={args.start_fraction}; initial sigma={manifest['initial_sigma_A']:.4f} A")
        for warning in manifest['warnings']:
            print(f'WARNING: {warning}')
        if args.command == 'run':
            selected = run(args.output, model_dir=args.model_dir,
                           samples=args.samples, start=args.start_fraction, end=args.max_start_fraction,
                           step=args.fraction_step, min_success=args.min_success,
                           single_level=args.single_level, flash=args.flash)
            print(f"Selected successful sample: {selected['sample']}; score={selected['ranking_score']}")
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f'ERROR: {exc}\n')


if __name__ == '__main__':
    main()
##end##
