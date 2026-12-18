# Timing Boltz-2 affinity

Use the eight MF-PCBA targets in the [Boltzina](https://github.com/ohuelab/boltzina/releases/tag/v1.0.1) test set. We took 125 actives and 875 inactives
per target (`Active_v2`), single fragments with at most 56 heavy atoms. The exact compound
lists and alignments are not included.

Give [cf-af3](../../af3/affinity/README.md) and Boltz 2.2.1 the same protein (A), ligand
SMILES (B) and A3M (up to 8,192 sequences). Supply the alignment inline as `unpairedMsa`
in JSON and by path as `msa` in YAML. Set B as the affinity binder in YAML.

Use one H100 per target with weights and chemical data cached locally. We built cf-af3
with CUDA 13.1.1, `-O1 -arch=sm_90a --use_fast_math --default-stream per-thread`.

For each block of 50, run the first command in a separate terminal, then the second once
per input with fresh output paths. Stop the server after the block. Run the third command
once for the same 50 inputs in a directory, with the server stopped.

```bash
./cf-af3 --model=boltz2 --fast --weights-dir="$PWD/weights" --serve="$PWD/queue" --affinity="$PWD/head.bin"

./cf-af3 --model=boltz2 --fast --weights-dir="$PWD/weights" --server="$PWD/queue" --affinity=resident \
  --job=job.json --out=complex.cif --seed=42 --structure-recycles=3 --structure-steps=200 \
  --recycles=5 --steps=200 --samples=5

boltz predict yaml/ --out_dir output --num_workers 0 --seed 42 --max_msa_seqs 8192 \
  --recycling_steps 3 --sampling_steps 200 --diffusion_samples 1 \
  --sampling_steps_affinity 200 --diffusion_samples_affinity 5
```

Alternate which method runs first by block and target, starting with cf-af3 for the first
target in sorted order. Time cf-af3 from server launch to exit, including all clients,
and Boltz from launch to exit. Exclude input preparation, data staging and cleanup.

Rank by decreasing `affinity_probability_binary` within each target. AUROC counts an
active ranked above an inactive as a win and a tie as half a win. Divide the active
fraction in the top ten by 0.125 for EF1%, splitting ties at the cutoff. Average each
metric over the eight targets with equal weight.
