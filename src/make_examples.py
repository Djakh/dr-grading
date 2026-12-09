"""Copy a few held-out test images (one or two per grade) into app/examples/ for the demo."""
import os
import shutil

import pandas as pd

from src.common import CLASS_NAMES


def main(img_dir="data/processed/images_256", splits="data/splits.csv", out="app/examples", per_class=2):
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(splits)
    df = df[df.split == "test"]
    for g in range(5):
        for k, i in enumerate(df[df.diagnosis == g].sample(per_class, random_state=1).id_code):
            name = f"{g}_{CLASS_NAMES[g].replace(' ', '')}_{k + 1}_{i}.png"
            shutil.copy(os.path.join(img_dir, f"{i}.png"), os.path.join(out, name))
    print("examples written to", out)


if __name__ == "__main__":
    main()
