"""Check rejection before the first GPU call using a placeholder weight header."""
import copy
import json
import subprocess
import tempfile
from pathlib import Path

fixture = json.loads(Path("fixtures/af3-jobs/streptavidin_biotin_smiles.json").read_text())
cases = []

def case(message, *flags):
    job = copy.deepcopy(fixture)
    cases.append((job, message, flags))
    return job

case("missing protein or ligand")["sequences"].pop()
case("missing protein or ligand")["sequences"].pop(0)
case("exactly one ligand")["sequences"][1]["ligand"]["id"] = ["B", "C"]
case("chain IDs")["sequences"][1]["ligand"]["id"] = "A"
case("one connected")["sequences"][1]["ligand"]["smiles"] = "CC.O"
case("standard protein")["sequences"][0]["protein"]["sequence"] = "MKX"
case("unsupported field dna")["sequences"].append({"dna": {"sequence":"AT", "id":"D"}})
case("unsupported field bondedAtomPairs")["bondedAtomPairs"] = [[["A",1,"CA"],["B",1,"C1"]]]
case("unsupported nonempty templates")["sequences"][0]["protein"]["templates"] = [{}]
case("unsupported nonempty modifications")["sequences"][0]["protein"]["modifications"] = [{}]
case("paired MSA unsupported")["sequences"][0]["protein"]["pairedMsa"] = ">q\nA"
case("A3M query")["sequences"][0]["protein"]["unpairedMsa"] = ">q\nA"
case("one seed")["modelSeeds"] = [0,1]
case("unsupported", "--batch=unused")
case("unsupported", "--gpus=2")
case("invalid --samples", "--samples=0")
case("conflicting", "--exact", "--fast")
case("duplicate", "--samples=1", "--samples=2")

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)
    (path / "head").write_bytes(b"B2AF1\n")
    for i, (job, message, flags) in enumerate(cases):
        (path / "job.json").write_text(json.dumps(job))
        out = path / f"{i}.cif"
        proc = subprocess.run(["./cf-af3", "--model=boltz2", f"--job={path}/job.json",
                               f"--affinity={path}/head", f"--out={out}", *flags],
                              capture_output=True, text=True, timeout=10)
        if proc.returncode != 1 or message not in proc.stderr or list(path.glob(out.name + "*")):
            raise AssertionError((i, message, proc.returncode, proc.stderr))
print(f"{len(cases)} rejections passed")
