"""Compare native token selection against the installed Boltz AffinityCropper."""
import argparse
import json
from pathlib import Path

import numpy as np
from boltz.data.crop.affinity import AffinityCropper
from boltz.data.types import TokenBondV2, TokenV2, Tokenized


def check(job, output):
    original = json.loads(Path(job).read_text())
    ids = []
    for entity in original["sequences"]:
        if "protein" in entity:
            chains = entity["protein"]["id"]
            ids.extend([chains] if isinstance(chains, str) else chains)
    raw = np.loadtxt(output + ".centers.tsv", dtype=np.float32, ndmin=2)
    tokens = np.zeros(len(raw), dtype=TokenV2)
    tokens["token_idx"] = np.arange(len(raw))
    tokens["affinity_mask"] = raw[:, 0]
    tokens["mol_type"] = raw[:, 0] * 3
    tokens["asym_id"] = raw[:, 1] - 1
    tokens["res_idx"] = raw[:, 2] - 1
    tokens["atom_num"] = raw[:, 3]
    tokens["center_coords"] = raw[:, 4:]
    tokens["resolved_mask"] = True
    reference = AffinityCropper().crop(
        Tokenized(tokens, np.zeros(0, dtype=TokenBondV2), None, {}),
        max_tokens=256, max_atoms=2048,
    ).tokens
    positions = {}
    for token in reference:
        if not token["affinity_mask"]:
            positions.setdefault(ids[token["asym_id"]], []).append(int(token["res_idx"]) + 1)
    pocket = json.loads(Path(output + ".pocket.json").read_text())
    prediction = json.loads(Path(output + ".affinity.json").read_text())
    if not (positions == pocket["modelResidueNumbering"] == pocket["residueNumbering"]
            and len(reference) == prediction["tokens"]):
        raise ValueError("native crop differs from Boltz")
    print("Exact residue match", len(tokens), "->", len(reference),
          {chain: len(res) for chain, res in positions.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("output")
    args = parser.parse_args()
    check(args.job, args.output)
