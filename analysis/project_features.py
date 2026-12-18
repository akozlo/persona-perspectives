"""Project newly extracted states into the study word bases or SAE dictionary."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from scipy import sparse
from collect_probes import DATA, MODELS, SYSTEMS


def project(args):
    if args.sae:
        import torch

        if args.model != "llama31_8b":
            raise ValueError("Llama 3.1 8B only")
        digest = hashlib.sha256()
        with args.sae.open("rb") as f:
            for block in iter(lambda: f.read(2 ** 20), b""):
                digest.update(block)
        assert (
            digest.hexdigest() == "de3f94ce3c11c7fbae1b5920a7d2c9c60d215cd09a58d0ab577e4ebf300273d9"
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        state = torch.load(args.sae, weights_only=True, map_location="cpu", mmap=True)
        enc, bias, center = [state[k].cuda() for k in ("encoder.weight", "encoder.bias", "b_dec")]
        threshold = float(state["threshold"])
    for task in ["truth", "morality"]:
        root = args.states / args.model / task
        folder = root / ("sae_features" if args.sae else "word")
        folder.mkdir(parents=True, exist_ok=True)
        basis = np.load(DATA / "features" / args.model / task / "word/basis.npy")
        for person in SYSTEMS:
            for kind in ["ordinary", "political"]:
                stem = f"{kind}_{person}"
                x = np.load(root / ("sae" if args.sae else "raw") / (stem + ".npy"), mmap_mode="r")
                dest = folder / (stem + (".npz" if args.sae else ".npy"))
                if dest.exists():
                    raise FileExistsError(dest)
                if args.sae:
                    pieces = []
                    with torch.inference_mode():
                        for i in range(0, len(x), 128):
                            z = torch.nn.functional.linear(
                                torch.tensor(x[i : i + 128], device="cuda") - center, enc, bias
                            ).relu()
                            pieces.append(sparse.csr_matrix((z * (z > threshold)).cpu().numpy()))
                    sparse.save_npz(dest, sparse.vstack(pieces, format="csr"))
                else:
                    np.save(
                        dest,
                        np.concatenate(
                            [x[i : i + 256].astype(float) @ basis for i in range(0, len(x), 256)]
                        ),
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--states", required=True, type=Path)
    parser.add_argument("--sae", type=Path)
    project(parser.parse_args())
