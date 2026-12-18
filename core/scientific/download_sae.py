"""Download the pinned main-figure SAE and verify its exact study digest."""
from pathlib import Path
import argparse
import hashlib
import shutil

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    expected='de3f94ce3c11c7fbae1b5920a7d2c9c60d215cd09a58d0ab577e4ebf300273d9'
    if a.output.exists():
        if hashlib.sha256(a.output.read_bytes()).hexdigest()!=expected:raise ValueError('Existing SAE hash mismatch')
        return
    from huggingface_hub import hf_hub_download
    path=hf_hub_download('andyrdt/saes-llama-3.1-8b-instruct','resid_post_layer_19/trainer_2/ae.pt',revision='68226a9ff81811b89d93ad5c54064aae7927cc19')
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:raise ValueError('Downloaded SAE hash mismatch')
    a.output.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,a.output)

if __name__=='__main__':main()
