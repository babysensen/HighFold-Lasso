# Integration

## Covalent Connectivity

This export retains original AF3 bond handling. Additional protein intrachain
covalent-connectivity and cyclic-offset implementations are not bundled.
The input workflow preserves standard `bondedAtomPairs` declarations at every
noise level, but declarations alone do not add polymer-polymer bond features.
Integrate any required connectivity extension separately, including its feature
path and configuration, then reinstall the modified AF3 package. No placeholder
configuration hook or additional trained weights are provided.

## Low-Noise Files

Changes relative to the pinned original AF3 source are enclosed in Python/TOML
comments `##start##` and `##end##`. New Python files are marked as a whole;
original AF3 license headers are retained. These comments only identify edits:
they do not change execution or provide a covalent-connectivity implementation.

The following files are relative to `alphafold3/src/alphafold3/` in this project.
For an existing AF3 checkout, the destination is its `src/alphafold3/` directory
with the same relative paths:

| File | Purpose |
|---|---|
| `common/folding_input.py` | Parse and serialize `partialDiffusion` settings |
| `model/partial_diffusion.py` | Map scaffold atoms to model coordinates |
| `model/feat_batch.py` | Carry partial-diffusion features |
| `model/pipeline/pipeline.py` | Construct partial-diffusion features |
| `model/model.py` | Select the low-noise sampler |
| `model/network/diffusion_head.py` | Reference initialization and noise schedule |

The four directories are `common/`, `model/`, `model/pipeline/` and
`model/network/`. The data path is:

```text
partialDiffusion JSON
  -> common/folding_input.py
  -> model/pipeline/pipeline.py + model/partial_diffusion.py
  -> model/feat_batch.py
  -> model/model.py
  -> model/network/diffusion_head.py
```

The external controller is separate from these six AF3 files:

| Project-root file | Purpose |
|---|---|
| `highfold_lasso.py` | `prepare`, `run` and `select` command-line entry points |
| `hflasso/prepare.py` | Normalize the scaffold; construct template, reference and bond declarations |
| `hflasso/workflow.py` | Retry noise levels; assess samples; select successful outputs by confidence |
| `hflasso/geometry.py` | Evaluate geometric threading and isopeptide distance |

These files form one change set; replacing only `diffusion_head.py` is not
sufficient. The base is AF3 commit `2f40800a3a79926dfaf08f4ba535704e405514dd`.
Files may be copied directly into that unmodified base. For an already modified
AF3 tree, merge the low-noise changes instead of overwriting existing
covalent features. Reinstall the resulting package and use this project's
`highfold_lasso.py` entry point. The bundled `alphafold3/run_alphafold.py` is the
unchanged original AF3 runner. A fresh installation of the bundled tree already
contains the low-noise changes.

## Input Annotations

Soft template and low-noise reference always point to the same normalized
`scaffold.cif`. Optional `annotations.json` fields:

```json
{
  "ring_length": 8,
  "loop_length": 5,
  "disulfides": [[4, 18]],
  "extra_bonds": [],
  "parents": {"SME": "M"},
  "userCCDPath": "custom_components.cif"
}
```

The values above are schematic, not a real lasso specification. Ring length
identifies the N-terminal isopeptide donor (Asp CG or Glu CD). The historical
threading test begins at 1-based `ring_length + loop_length`; when metadata is
omitted, the scaffold's unique crossing determines this start. Explicit metadata
is recommended for reproducing a dataset with preassigned region labels.
These labels determine the bond endpoints and geometric screen, not an
injection mask: initialization still uses the whole supplied scaffold. They
are optional overrides when automatic identification is unambiguous.
SSBOND/mmCIF disulfide records take priority over geometric inference; otherwise
unique Cys SG pairs <2.5 A are used, not sequence guessing. Inference requires
explicit confirmation when two or more Cys remain unresolved.
Review `preparation.json`, especially residue mapping, bonds and warnings.
