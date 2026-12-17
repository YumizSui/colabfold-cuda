"""Extract only affinity tensors from the official Boltz 2.2.1 checkpoint."""
import argparse
import collections
import hashlib
import io
import math
from pathlib import Path
import pickle
import zipfile

# Allow only the exact reviewed metadata. The archive's data files are raw
# float32 tensors. The ZIP reader also verifies their individual CRCs.
INDEX_SHA256 = "ceccee17c7beb94b60d56bba9be694f355526cc1184ee7262948560f246e7751"


class Metadata:
    def __init__(self, *args, **kwargs):
        pass


def tensor(storage, offset, shape, stride, *_):
    return storage, offset, shape, stride


class Index(pickle.Unpickler):
    def persistent_load(self, item):
        return item[2], item[4]

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return tensor
        return Metadata


def extract(path):
    with zipfile.ZipFile(path) as archive:
        index = archive.read("ensemble_mix/data.pkl")
        if hashlib.sha256(index).hexdigest() != INDEX_SHA256:
            raise ValueError("Unsupported checkpoint metadata. Use the original boltz2_aff.ckpt")
        state = Index(io.BytesIO(index)).load()["state_dict"]
        result = {}
        for key, record in state.items():
            if not key.startswith(("affinity_module1.", "affinity_module2.")):
                continue
            (storage, size), offset, shape, stride = record
            if (offset or size != math.prod(shape) or
                    any(s != math.prod(shape[i+1:]) for i, s in enumerate(stride))):
                raise ValueError(f"Unexpected tensor layout for {key}")
            data = archive.read(f"ensemble_mix/data/{storage}")
            if len(data) != size * 4:
                raise ValueError(f"Unexpected byte count for {key}")
            result[key] = data
        if len(result) != 520:
            raise ValueError("Expected two Boltz affinity modules")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tensors = extract(args.checkpoint)
    with args.output.open("xb") as out:
        out.write(b"B2AF1\n")
        for key, data in sorted(tensors.items()):
            out.write(f"{key} {len(data)//4}\n".encode("ascii"))
            out.write(data)


if __name__ == "__main__":
    main()
