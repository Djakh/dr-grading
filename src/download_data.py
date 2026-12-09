"""Download the APTOS 2019 Blindness Detection training set.

Option A (official, recommended): Kaggle API. You must have a Kaggle account,
accept the competition rules at
https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules
and place your kaggle.json token in ~/.kaggle/.

    python -m src.download_data --source kaggle

Option B: a public Hugging Face mirror with the original file layout
(train.csv + train_images/*.png, 3,662 images, ~8 GB). The images are the
same, but the competition licence terms still apply to their use.

    python -m src.download_data --source hf

Both options produce data/raw/data/train.csv and data/raw/data/train_images/.
"""
import argparse
import os
import subprocess
import zipfile

HF_REPO = "Tejaswini628/aptos-fundus-images"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["kaggle", "hf"], default="kaggle")
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.source == "kaggle":
        subprocess.run(["kaggle", "competitions", "download", "-c", "aptos2019-blindness-detection",
                        "-p", args.out], check=True)
        z = os.path.join(args.out, "aptos2019-blindness-detection.zip")
        dst = os.path.join(args.out, "data")
        with zipfile.ZipFile(z) as f:
            members = [m for m in f.namelist() if m.startswith("train_images/") or m == "train.csv"]
            f.extractall(dst, members=members)
        os.remove(z)
    else:
        from huggingface_hub import snapshot_download
        snapshot_download(HF_REPO, repo_type="dataset", local_dir=args.out, max_workers=8,
                          allow_patterns=["data/train.csv", "data/train_images/*"])
    n = len(os.listdir(os.path.join(args.out, "data", "train_images")))
    print(f"downloaded {n} training images to {args.out}/data")


if __name__ == "__main__":
    main()
