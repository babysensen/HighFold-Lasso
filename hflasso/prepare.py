##start##
"""One structure supplies both the soft template and low-noise coordinates."""

import hashlib
import json
import math
from pathlib import Path

from Bio.PDB import MMCIFIO, MMCIFParser, PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.Data.PDBData import protein_letters_3to1
import numpy as np

from .geometry import crossings, evaluate

PARENTS = {'SME': 'M', 'DTR': 'W', '5CW': 'W', 'PQ4': 'Y', 'WWB': 'W', 'MSE': 'M'}
ALIASES = {'ASX': 'ASP', 'GLX': 'GLU', 'ANX': 'ASN',
           'HID': 'HIS', 'HIE': 'HIS', 'HIP': 'HIS', 'CYX': 'CYS'}


def read_chain(path, chain=None, model_index=1):
    path = Path(path)
    parser = MMCIFParser(QUIET=True) if path.suffix.lower() in {'.cif', '.mmcif'} else PDBParser(QUIET=True)
    structure = parser.get_structure('scaffold', path)
    models = list(structure)
    if not 1 <= model_index <= len(models):
        raise ValueError(f'Model {model_index} not found.')
    model = models[model_index - 1]
    chains = [c for c in model if any('CA' in r and 'N' in r for r in c)]
    if chain is None:
        if len(chains) != 1:
            raise ValueError('Select exactly one peptide with --chain.')
        selected = chains[0]
    else:
        if chain not in model:
            raise ValueError(f'Chain {chain!r} not found.')
        selected = model[chain]
    residues = []
    for residue in selected:
        if not any(a in residue for a in ('N', 'CA', 'C')):
            continue
        missing = {'N', 'CA', 'C', 'O'} - set(residue.child_dict)
        if missing:
            raise ValueError(f'Incomplete backbone at {residue.id}: missing {sorted(missing)}')
        atoms = {}
        for atom in residue:
            if atom.element.upper() in {'H', 'D'}:
                continue
            xyz = np.asarray(atom.coord, dtype=float)
            if not np.isfinite(xyz).all():
                raise ValueError('Non-finite scaffold coordinates.')
            atoms[atom.name] = (xyz, atom.element, float(atom.bfactor))
        residues.append({'name': ALIASES.get(residue.resname, residue.resname),
                         'original_name': residue.resname,
                         'original_id': [selected.id, residue.id[1], residue.id[2].strip()],
                         'atoms': atoms})
    if len(residues) < 5:
        raise ValueError('No complete lasso peptide found.')
    return residues


def sigma_from_fraction(start):
    if not math.isfinite(start) or not 0 <= start < 1:
        raise ValueError('start-fraction must be in [0, 1); larger means LESS noise.')
    return 16.0 * (160.0 ** (1 / 7) + start * (0.0004 ** (1 / 7) - 160.0 ** (1 / 7))) ** 7


def infer_regions(residues, metadata):
    ring = metadata.get('ring_length')
    if ring is None:
        n = residues[0]['atoms']['N'][0]
        candidates = []
        for i, residue in enumerate(residues, 1):
            atom = {'ASP': 'CG', 'GLU': 'CD'}.get(residue['name'])
            if (3 <= i < len(residues) - 1 and atom in residue['atoms']
                    and np.linalg.norm(n - residue['atoms'][atom][0]) < 4.0):
                if crossings(residues, i, 1):
                    candidates.append(i)
        if len(candidates) != 1:
            raise ValueError(f'Ambiguous/missing isopeptide ring ({candidates}); provide --metadata.')
        ring = candidates[0]
    ring = int(ring)
    if not 3 <= ring < len(residues) - 1:
        raise ValueError('Invalid ring_length.')
    hits = crossings(residues, ring, 1)
    loop = metadata.get('loop_length')
    if loop is None:
        if len(hits) != 1:
            raise ValueError(f'Ambiguous/missing crossing {hits}; provide loop_length in --metadata.')
        loop = hits[0][0] - ring
    loop = int(loop)
    result = evaluate(residues, ring, loop)
    if not result['success']:
        raise ValueError(f'Input scaffold fails threading AND iso<4 A screen: {result}')
    return ring, loop, result


def declared_disulfides(path, residues):
    """Read SS connectivity records; do not infer long SG pairs from sequence."""
    path = Path(path)
    mapping = {tuple(r['original_id']): i for i, r in enumerate(residues, 1)}
    raw_pairs = []
    if path.suffix.lower() in {'.cif', '.mmcif'}:
        cif = MMCIF2Dict(str(path))
        for index, kind in enumerate(cif.get('_struct_conn.conn_type_id', [])):
            if not kind.startswith('disulf'):
                continue
            pair = []
            for partner in ('ptnr1', 'ptnr2'):
                def value(key, default=None):
                    values = cif.get(key)
                    return values[index] if values is not None else default
                chain = value(f'_struct_conn.{partner}_auth_asym_id')
                residue = value(f'_struct_conn.{partner}_auth_seq_id')
                if chain is None or residue is None:
                    # Resolve label IDs through atom_site, not author numbering.
                    label_chain = value(f'_struct_conn.{partner}_label_asym_id')
                    label_res = value(f'_struct_conn.{partner}_label_seq_id')
                    matches = [i for i, (c, r) in enumerate(zip(
                        cif.get('_atom_site.label_asym_id', []),
                        cif.get('_atom_site.label_seq_id', []), strict=True))
                        if c == label_chain and r == label_res]
                    if not matches:
                        raise ValueError('Cannot resolve SS label IDs; provide metadata.disulfides.')
                    row = matches[0]
                    chain = cif['_atom_site.auth_asym_id'][row]
                    residue = cif['_atom_site.auth_seq_id'][row]
                code = value(f'_struct_conn.pdbx_{partner}_PDB_ins_code', '')
                pair.append((chain, int(residue), '' if code in {'.', '?'} else code))
            raw_pairs.append(pair)
    else:
        # PDB SSBOND is a fixed-column record, unlike free-form text headers.
        for line in path.read_text().splitlines():
            if line.startswith('SSBOND'):
                raw_pairs.append([(line[15].strip() or ' ', int(line[17:21]), line[21].strip()),
                                  (line[29].strip() or ' ', int(line[31:35]), line[35].strip())])
    pairs = []
    for pair in raw_pairs:
        if not any(p in mapping for p in pair):
            continue
        if not all(p in mapping for p in pair):
            raise ValueError('SS record has an unmapped/outside-chain residue; monomer input required.')
        mapped = sorted(mapping[p] for p in pair)
        if mapped not in pairs:
            pairs.append(mapped)
    return pairs


def make_cif(residues, sequence, destination):
    """Write polymer-aware mmCIF using Biopython's structured CIF writer."""
    n = len(residues)
    ids = [str(i) for i in range(1, n + 1)]
    names = [r['name'] for r in residues]
    cif = {
        'data_': 'lasso_scaffold', '_entry.id': 'lasso_scaffold',
        '_pdbx_audit_revision_history.revision_date': '1970-01-01',
        '_entity.id': '1', '_entity.type': 'polymer',
        '_struct_asym.id': 'A', '_struct_asym.entity_id': '1',
        '_entity_poly.entity_id': '1', '_entity_poly.type': 'polypeptide(L)',
        '_entity_poly.pdbx_seq_one_letter_code': ''.join(
            protein_letters_3to1.get(r['name'], f"({r['name']})") for r in residues),
        '_entity_poly.pdbx_seq_one_letter_code_can': sequence,
        '_entity_poly.pdbx_strand_id': 'A',
        '_entity_poly_seq.entity_id': ['1'] * n,
        '_entity_poly_seq.num': ids, '_entity_poly_seq.mon_id': names,
        '_entity_poly_seq.hetero': ['n'] * n,
    }
    scheme = {'asym_id': ['A'] * n, 'entity_id': ['1'] * n, 'seq_id': ids,
              'mon_id': names, 'ndb_seq_num': ids, 'pdb_seq_num': ids, 'auth_seq_num': ids,
              'pdb_mon_id': names, 'auth_mon_id': names, 'pdb_strand_id': ['A'] * n,
              'pdb_ins_code': ['.'] * n}
    cif.update({f'_pdbx_poly_seq_scheme.{k}': v for k, v in scheme.items()})
    columns = ('group_PDB id type_symbol label_atom_id label_alt_id label_comp_id '
               'label_asym_id label_entity_id label_seq_id pdbx_PDB_ins_code '
               'Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv auth_seq_id '
               'auth_comp_id auth_asym_id auth_atom_id pdbx_PDB_model_num').split()
    table = {c: [] for c in columns}
    serial = 0
    for i, res in enumerate(residues, 1):
        for name, (xyz, element, bfactor) in res['atoms'].items():
            serial += 1
            row = ['ATOM', serial, element, name, '.', res['name'], 'A', 1, i, '.',
                   *[f'{x:.6f}' for x in xyz], 1.0, bfactor, i, res['name'], 'A', name, 1]
            for col, value in zip(columns, row, strict=True):
                table[col].append(str(value))
    cif.update({f'_atom_site.{k}': v for k, v in table.items()})
    writer = MMCIFIO()
    writer.set_dict(cif)
    writer.save(str(destination))


def prepare(scaffold, output, *, chain=None, model_index=1, metadata=None,
            start_fraction=0.74, seeds=(1,)):
    sigma = sigma_from_fraction(start_fraction)
    metadata = metadata or {}
    extra = set(metadata) - {'ring_length', 'loop_length', 'disulfides', 'extra_bonds', 'parents', 'userCCDPath'}
    if extra:
        raise ValueError(f'Unknown metadata fields: {sorted(extra)}')
    residues = read_chain(scaffold, chain, model_index)
    parents = PARENTS | metadata.get('parents', {})
    sequence, modifications = '', []
    for i, res in enumerate(residues, 1):
        parent = protein_letters_3to1.get(res['name'], parents.get(res['name']))
        if parent not in set(protein_letters_3to1.values()):
            raise ValueError(f"Unknown parent for {res['name']}; provide metadata.parents (CCD retained).")
        sequence += parent
        if res['name'] not in protein_letters_3to1:
            modifications.append({'ptmType': res['name'], 'ptmPosition': i})
    ring, loop, initial_screen = infer_regions(residues, metadata)
    donor_atom = {'ASP': 'CG', 'GLU': 'CD'}[residues[ring - 1]['name']]
    # Standard AF3 bond declarations; connectivity extensions are separate.
    bonds = [[['A', 1, 'N'], ['A', ring, donor_atom]]]
    ss = metadata.get('disulfides')
    ss_source = 'explicit_metadata' if ss is not None else 'geometry'
    sg = [i for i, r in enumerate(residues, 1) if r['name'] == 'CYS' and 'SG' in r['atoms']]
    if ss is None:
        ss = declared_disulfides(scaffold, residues)
        if ss:
            ss_source = 'structure_records'
        else:
            ss = [[i, j] for i in sg for j in sg if i < j and
                  np.linalg.norm(residues[i - 1]['atoms']['SG'][0] - residues[j - 1]['atoms']['SG'][0]) < 2.5]
    used = []
    for i, j in ss:
        if i == j or i not in sg or j not in sg or i in used or j in used:
            raise ValueError('Ambiguous/invalid disulfide endpoints; specify unique pairs in metadata.')
        used += [i, j]
        bonds.append([['A', i, 'SG'], ['A', j, 'SG']])
    bonds += metadata.get('extra_bonds', [])
    seen = set()
    for pair in bonds:
        if len(pair) != 2:
            raise ValueError(f'Invalid bond: {pair}')
        for c, r, a in pair:
            if c != 'A' or not isinstance(r, int) or not 1 <= r <= len(residues) or a not in residues[r - 1]['atoms']:
                raise ValueError(f'Bond endpoint not present in scaffold: {(c, r, a)}')
        key = tuple(sorted(tuple(atom) for atom in pair))
        if key in seen or key[0] == key[1]:
            raise ValueError(f'Duplicate/self bond: {pair}')
        seen.add(key)
    out = Path(output).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output directory must be new or empty; existing results are not overwritten.')
    out.mkdir(parents=True, exist_ok=True)
    cif_path = out / 'scaffold.cif'
    make_cif(residues, sequence, cif_path)
    protein = {'id': 'A', 'sequence': sequence, 'unpairedMsa': '', 'pairedMsa': '',
               'templates': [{'mmcifPath': 'scaffold.cif', 'queryIndices': list(range(len(residues))),
                              'templateIndices': list(range(len(residues)))}], 'modifications': modifications}
    data = {'name': 'lasso', 'dialect': 'alphafold3', 'version': 4, 'modelSeeds': list(seeds),
            'sequences': [{'protein': protein}], 'bondedAtomPairs': bonds,
            'partialDiffusion': {'referencePath': 'scaffold.cif', 'chainId': 'A', 'startFraction': start_fraction}}
    if metadata.get('userCCDPath'):
        data['userCCD'] = Path(metadata['userCCDPath']).read_text()
    manifest = {'source_file': str(Path(scaffold).resolve()),
                'source_sha256': hashlib.sha256(Path(scaffold).read_bytes()).hexdigest(),
                'scaffold_sha256': hashlib.sha256(cif_path.read_bytes()).hexdigest(),
                'sequence': sequence, 'ring_length': ring, 'loop_length': loop,
                'region_source': 'explicit' if 'loop_length' in metadata else 'inferred_from_scaffold_crossing',
                'model_index': model_index, 'modifications': modifications,
                'bondedAtomPairs': bonds, 'initial_screen': initial_screen,
                'disulfide_source': ss_source,
                'connectivity_requires_review': len(set(sg) - set(used)) >= 2 and 'disulfides' not in metadata,
                'start_fraction': start_fraction, 'initial_sigma_A': sigma,
                'covalent_extension_included': False,
                'warnings': ([f'Unpaired Cys positions: {sorted(set(sg) - set(used))}; check metadata.disulfides.']
                             if set(sg) - set(used) else []),
                'residue_mapping': [{'position': i, 'source': r['original_id'],
                                     'original_name': r['original_name'], 'name': r['name']}
                                    for i, r in enumerate(residues, 1)]}
    (out / 'input.json').write_text(json.dumps(data, indent=2) + '\n')
    (out / 'preparation.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return data, manifest
##end##
