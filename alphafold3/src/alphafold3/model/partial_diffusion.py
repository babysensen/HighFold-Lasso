##start##
# HF-Lasso scaffold mapping. Distributed under CC BY-NC-SA 4.0.
"""Coordinate features for projection-free partial diffusion, not bond features."""

import dataclasses
from typing import Self

from Bio.PDB import MMCIFParser, PDBParser
import jax
import numpy as np


@dataclasses.dataclass(frozen=True)
class PartialDiffusionInfo:
  reference_positions: np.ndarray
  reference_mask: np.ndarray
  start_fraction: np.ndarray

  @classmethod
  def compute_features(cls, reference_file, token_atoms_layout, *,
                       start_fraction, reference_chain_id='A') -> Self:
    parser = (MMCIFParser(QUIET=True) if reference_file.lower().endswith(
        ('.cif', '.mmcif')) else PDBParser(QUIET=True))
    models = list(parser.get_structure('reference', reference_file))
    if len(models) != 1:
      raise ValueError('Reference must have one model; prepare it with highfold_lasso.py.')
    if reference_chain_id not in models[0]:
      raise ValueError(f'Reference lacks chain {reference_chain_id}.')
    atoms = {}
    for res in models[0][reference_chain_id]:
      if res.id[2].strip():
        raise ValueError('Normalize reference insertion codes with highfold_lasso.py.')
      for atom in res:
        key = (int(res.id[1]), atom.name.strip())
        if key in atoms:
          raise ValueError(f'Duplicate reference atom: {key}')
        atoms[key] = np.asarray(atom.coord, np.float32)
    positions = np.zeros((*token_atoms_layout.shape, 3), np.float32)
    mask = np.zeros(token_atoms_layout.shape, bool)
    # Map per atom, including atomized NCAA tokens, rather than assuming one
    # token per residue. Padding remains unmapped and receives stock noise.
    for index in np.ndindex(token_atoms_layout.shape):
      if str(token_atoms_layout.chain_id[index]) != reference_chain_id:
        continue
      name = str(token_atoms_layout.atom_name[index])
      if not name:
        continue
      key = (int(token_atoms_layout.res_id[index]), name)
      if key in atoms:
        positions[index] = atoms[key]
        mask[index] = True
      elif name == 'CA':
        raise ValueError(f'Missing reference CA: {key}')
    if not mask.any() or not np.isfinite(positions).all():
      raise ValueError('Reference mapping is empty or contains non-finite coordinates.')
    return cls(positions, mask, np.asarray(start_fraction, np.float32))

  @classmethod
  def from_data_dict(cls, batch) -> Self:
    return cls(batch['partial_diffusion_reference_positions'],
               batch['partial_diffusion_reference_mask'],
               batch['partial_diffusion_start_fraction'])

  def as_data_dict(self):
    return {
        'partial_diffusion_reference_positions': np.asarray(self.reference_positions, np.float32),
        'partial_diffusion_reference_mask': np.asarray(self.reference_mask, np.float32),
        'partial_diffusion_start_fraction': np.asarray(self.start_fraction, np.float32),
    }


jax.tree_util.register_dataclass(
    PartialDiffusionInfo,
    data_fields=[f.name for f in dataclasses.fields(PartialDiffusionInfo)],
    meta_fields=[],
)
##end##
