"""Replay cf-af3's exact head inputs with the official Boltz 2.2.1 modules."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from boltz.model.modules.affinity import AffinityModule


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trusted_checkpoint", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--atol", type=float, default=1e-3)
    args = parser.parse_args()
    data = json.loads(args.prediction.read_text())
    n = data["tokens"]
    raw = torch.from_numpy(np.fromfile(str(args.prediction) + ".inputs", dtype="<f4"))
    mask, xyz, s, z = raw.split([n, n * 3, n * 384, n * n * 128])
    cross = (mask[:, None] + mask[None, :]).bool()
    feats = dict(token_to_rep_atom=torch.eye(n)[None], token_pad_mask=torch.ones(1, n),
                 affinity_token_mask=mask[None], mol_type=mask[None].long() * 3)
    weights = torch.load(args.trusted_checkpoint, map_location="cpu", mmap=True,
                         weights_only=False)["state_dict"]
    ref = {}
    for index, depth in enumerate((8, 4), 1):
        prefix = f"affinity_module{index}."
        model = AffinityModule(384, 128, dict(num_blocks=depth, dropout=0.0),
                               dict(token_s=384, num_blocks=0, num_heads=4,
                                    activation_checkpointing=False)).eval()
        model.load_state_dict({k[len(prefix):]: v for k, v in weights.items()
                               if k.startswith(prefix)}, strict=True)
        out = model(s.reshape(1, n, 384), z.reshape(1, n, n, 128) * cross[..., None],
                    xyz.reshape(1, n, 3), feats, use_kernels=False)
        ref[f"affinity_pred_value{index}"] = out["affinity_pred_value"].item()
        ref[f"affinity_probability_binary{index}"] = out["affinity_logits_binary"].sigmoid().item()
    for k in ("affinity_pred_value", "affinity_probability_binary"):
        ref[k] = (ref[k + "1"] + ref[k + "2"]) / 2
    for key, value in ref.items():
        print(key, "native", data[key], "torch", value, "abs", abs(value - data[key]))
    np.testing.assert_allclose([data[key] for key in ref], list(ref.values()),
                               rtol=0, atol=args.atol, equal_nan=False)


if __name__ == "__main__":
    main()
