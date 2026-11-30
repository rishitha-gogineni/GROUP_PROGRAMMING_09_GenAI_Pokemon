"""Build standalone Kaggle submission archives for A-K1 and A-K2."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
TEAM = SOURCE.parents[2]


def package(model_number, output_dir):
    model_id = f"A-K{model_number}"

    files = {
        "main.py": SOURCE / "kaggle_inference.py",
        "model.json": SOURCE / f"model_{model_number}.json",
        "deck.csv": TEAM / "submissions" / "kavya" / model_id / "deck.csv",
    }

    for name, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(path)

    model = json.loads(files["model.json"].read_text())
    assert model["model_id"] == model_id

    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir / f"{model_id}.tar.gz"

    with tarfile.open(archive, "x:gz") as tar:
        for name, path in files.items():
            tar.add(path, arcname=name)

    with tarfile.open(archive, "r:gz") as tar:
        assert set(tar.getnames()) == set(files)
        for name, path in files.items():
            assert tar.extractfile(name).read() == path.read_bytes()

    print(f"SUCCESS: {archive}")
    print(f"Size: {archive.stat().st_size} bytes")
    print(f"SHA256: {hashlib.sha256(archive.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    for number in (1, 2):
        package(number, args.output_dir)
