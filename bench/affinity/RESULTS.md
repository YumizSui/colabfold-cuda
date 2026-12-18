# Boltz-2 affinity on H100

Eight MF-PCBA targets from [Boltzina](https://github.com/ohuelab/boltzina/releases/tag/v1.0.1), 1,000 compounds per target (125 active).
Both methods ran on the same H100 for each target, in blocks of 50. Times include startup,
the full fold, the pocket fold and scoring. See [REPRODUCE.md](REPRODUCE.md).

| method | scored | s per complex | speed-up | AUROC | EF1% | hits in the top 1% |
|---|---:|---:|---:|---:|---:|---:|
| Boltz 2.2.1 | 8,000 | 19.58 | 1x | 0.8016 | 5.40 | 54/80 |
| cf-af3 `--fast` (resident) | 8,000 | 2.70 | 7.25x | 0.8009 | 5.00 | 50/80 |

Speed-up is the ratio of summed wall times. We ranked each target by decreasing
`affinity_probability_binary` and averaged AUROC and enrichment at 1% (EF1%) across targets.
Hits count actives among the ten highest scores per target, summed over all eight targets.
