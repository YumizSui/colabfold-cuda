# Boltz-2 affinity

`cf-af3 --model=boltz2 --affinity=head.bin` folds the complex, refolds the binding pocket and scores
the sample with the highest ipTM. It writes the full structure, the pocket and the affinity scores.

## Quick start

Build [cf-af3](../README.md#quick-start) and export the two affinity heads once from
[boltz2_aff.ckpt](https://huggingface.co/boltz-community/boltz-2/blob/main/boltz2_aff.ckpt). Run from the top of the repository.

```bash
bash build.sh af3
python3 af3/affinity/export.py ~/.boltz/boltz2_aff.ckpt head.bin
./cf-af3 --model=boltz2 --fast --weights-dir="$PWD/weights" \
  --job=fixtures/af3-jobs/streptavidin_biotin_smiles.json \
  --affinity="$PWD/head.bin" --out="$PWD/complex.cif" --seed=42
cat complex.cif.affinity.json
```

## Input

One [job file](../README.md#a-job-file) with one or more standard protein chains and one ligand
(one connected SMILES or one CCD code). Give each chain a different upper-case letter.
An array of protein ids gives copies of the same sequence. An optional `unpairedMsa` is an inline
A3M with the query first. The pool holds up to 8,192 unique sequences per chain.

## Options

| option | default | |
|---|---|---|
| `--affinity=` | off | the exported heads |
| `--structure-recycles=`, `--structure-steps=` | 3, 200 | the full complex, one sample |
| `--recycles=`, `--steps=`, `--samples=` | 5, 200, 5 | the pocket |
| `--affinity-dump` | off | save the head inputs for [Checking it](#checking-it) |

Both folds take the same `--seed=`, `--weights-dir=` and precision (`--fast` by default, or `--exact`).

### Resident weights

Use a private directory for the server. Both folds share the structure weights.
The first pocket loads the affinity heads. Subsequent jobs reuse them and the head workspace.
Use the same precision on both sides and a fresh output per job. Restart to change weights.

```bash
# Terminal 1
./cf-af3 --model=boltz2 --serve="$PWD/queue" --affinity="$PWD/head.bin" --fast

# Terminal 2
./cf-af3 --model=boltz2 --server="$PWD/queue" --affinity=resident --fast \
  --job=fixtures/af3-jobs/streptavidin_biotin_smiles.json --out=served.cif --seed=42
```

On one H100 per target, the resident server took 2.70 s per complex against 19.58 s for
Boltz 2.2.1 (7.25x). See the [8,000-complex screen](../../bench/affinity/RESULTS.md)
for timing and enrichment.

## Output

For `--out=complex.cif`:

| file | |
|---|---|
| `complex.cif` | the full complex |
| `complex.cif.centers.tsv` | Cα and ligand atom coordinates and atom counts for the crop |
| `complex.cif.pocket.json` | the cropped job with chain ids, residue numbers and alignment columns |
| `complex.cif.pocket.cif` | the top-ranked pocket structure |
| `complex.cif.pocket_sampleN.cif` | sample N when there are several samples |
| `complex.cif.affinity.json` | the scores, pocket token count, ipTM and zero-based sample number |

Use `sample` in the JSON to find the scored pose. The usual structure ranking can pick a different one.
`affinity_pred_value` is the mean of the two predictions (log10 IC50 in µM, lower binds more strongly).
`affinity_probability_binary` is the mean of the two probabilities (higher ranks first for screening).
The keys ending in `1` and `2` give each head's scores. There is no molecular-weight correction.

## Weights and licence

The [structure weights](../README.md#weights-and-licence) are quantised, including with `--exact`.
`export.py` needs Python 3.9 or later and checks the checkpoint metadata before reading the heads.
The fold needs no Python. See the [Boltz licence](BOLTZ-LICENSE) and the [top licence](../../LICENSE).

## Limits and errors

- The full complex can exceed 256 tokens. The pocket takes at most 200 protein residues, 256 tokens
  and 2,048 atoms across chains. The first fold checks the ligand size. Over 56 heavy atoms gives a
  warning, over 128 an error.
- One seed and one GPU. No batch, paired or external MSAs, templates, modifications, nucleic acids,
  covalent links or constraints. Unknown fields and flags are refused.
- Use a fresh `.cif` output name. A nonzero exit can leave the full structure on disk.

## Checking it

```bash
python3 af3/affinity/reject.py
bash af3/affinity/smoke.sh ~/.boltz/boltz2_aff.ckpt "$PWD/weights" "$PWD/smoke"
```

The first checks refusals. The second runs a short fold, compares the crop and the heads, checks
the choice of sample and folds a protein alone. Use Boltz 2.2.1 and a trusted checkpoint for the
comparisons. `compare.py` loads it with `weights_only=False`.

For a job run with `--affinity-dump`:

```bash
python3 af3/affinity/compare_crop.py job.json complex.cif
python3 af3/affinity/compare.py ~/.boltz/boltz2_aff.ckpt complex.cif.affinity.json
```
