from pathlib import Path
from datasets import load_dataset

DATASET_NAME = "rajpurkar/squad"
DATA_PATH = Path(__file__).resolve().parent


def main():
    ds_dict = load_dataset(DATASET_NAME)

    for split_name, ds in ds_dict.items():
        out_path = DATA_PATH / f"{split_name}.parquet"
        ds.to_parquet(str(out_path))
        print(f"{split_name}: {len(ds)} satır -> {out_path}")

if __name__ == "__main__":
    main()