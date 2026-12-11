# HighFold-Lasso
HighFold-Lasso is an AlphaFold 3 (AF3) framework for lasso peptide structure prediction. It combines explicit covalent connectivity with scaffold-guided adaptive low-noise diffusion to generate and select structures with a threaded lasso topology.
A single valid lasso peptide scaffold (PDB or mmCIF) provides both **a soft template for AF3** and **the coordinates for low-noise initialization**.
![Uploading image.png…]()


## Installation
1. Set up a dedicated environment following the [AF3 installation guide](alphafold3/docs/installation.md). From the project root, run:
   ```bash
   pip install -r requirements-tools.txt
   pip install ./alphafold3
   build_data
   ```
2. The bundled AF3 source includes the low-noise initialization changes in the following files:
   ```text
   alphafold3/src/alphafold3/
   ├── common/folding_input.py           # Parse input settings
   └── model/
       ├── partial_diffusion.py          # Map scaffold coordinates
       ├── feat_batch.py                 # Pass low-noise features to the model
       ├── model.py                      # Select the sampler
       ├── pipeline/pipeline.py          # Build low-noise initialization features
       └── network/diffusion_head.py     # Add noise and apply denoising updates
   ```
   If you use an existing AF3 or HighFold4 source tree, merge the changes marked by `##start##` and `##end##` into the corresponding files, then reinstall. Apply the changes across all listed files and preserve any existing covalent connectivity code. See [INTEGRATION.md](INTEGRATION.md) for details.
3. Obtain the covalent connectivity implementation and permission to use it separately through [HighFold4](https://github.com/hongliangduan/HighFold4).

## Usage
Run the prediction with your lasso peptide scaffold:
```bash
python highfold_lasso.py run \
  --scaffold lasso.pdb \
  --output prediction \
  --model-dir /path/to/af3_parameters
```
To specify disulfide bonds or other covalent links, enter them in `examples/annotations.json` and add `--metadata examples/annotations.json` to the command.

## Sampling and output
- `start_fraction` defaults to `0.70`. Higher values correspond to lower initial noise. Each noise level produces five samples with 200 denoising steps per sample.
- A sample passes if **the tail threads the ring according to the geometric test** and **the distance between the atoms forming the isopeptide bond is <4 Å**.
- If fewer than two samples pass at a given noise level, HighFold-Lasso retries with lower initial noise. Among the samples that pass at the selected level, it returns the one with the highest `ranking_score`.
