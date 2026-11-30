"""Build standalone A-S1 and A-S2 submission archives (main.py, deck.csv, model.json, code)."""

import argparse
from pathlib import Path
import shutil
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parents[4]
MODEL_DIR = Path(__file__).resolve().parent
COMMON_FILES = (
    "team_a/__init__.py",
    "team_a/src/__init__.py",
    "team_a/src/contracts.py",
    "team_a/src/features.py",
    "team_a/src/heuristic.py",
    "team_a/src/models/__init__.py",
    "team_a/src/models/rishitha/__init__.py",
    "team_a/src/models/rishitha/ar1/__init__.py",
    "team_a/src/models/rishitha/ar1/features.py",
    "team_a/src/models/shashira/__init__.py",
    "team_a/src/models/shashira/agents.py",
    "team_a/src/models/shashira/value_model.py",
)
MODELS = {
    "A-S1": {"entrypoint": "as1/main.py", "model": "a_s1.json",
             "loaders": ["team_a/src/models/shashira/model_1.py"],
             "archive": "A-S1_Candidate_Value_Network.tar.gz"},
    "A-S2": {"entrypoint": "as2/main.py", "model": "a_s2.json",
             "loaders": ["team_a/src/models/shashira/model_2.py"],
             "archive": "A-S2_Dueling_Value_Network.tar.gz"},
    "A-S1-DQN": {"entrypoint": "as1dqn/main.py", "model": "a_s1_dqn.json",
                 "loaders": ["team_a/src/models/shashira/model_1.py",
                             "team_a/src/models/shashira/model_2.py",
                             "team_a/src/models/shashira/model_dqn.py"],
                 "archive": "A-S1-DQN_Candidate_Q_Network.tar.gz"},
    "A-S2-DQN": {"entrypoint": "as2dqn/main.py", "model": "a_s2_dqn.json",
                 "loaders": ["team_a/src/models/shashira/model_1.py",
                             "team_a/src/models/shashira/model_2.py",
                             "team_a/src/models/shashira/model_dqn.py"],
                 "archive": "A-S2-DQN_Dueling_Q_Network.tar.gz"},
}
DEFAULT_MODELS = ("A-S1", "A-S2")


def read_deck(path):
    values = [int(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
              if line.strip()]
    if len(values) != 60:
        raise ValueError("deck.csv must contain 60 integer card IDs")
    return values


def build_submission(model_id, deck_file, output_dir):
    spec = MODELS[model_id]
    deck_file = Path(deck_file).resolve()
    read_deck(deck_file)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / spec["archive"]
    with tempfile.TemporaryDirectory(prefix="shashira_submission_") as temporary:
        staging = Path(temporary)
        files = {"main.py": MODEL_DIR / spec["entrypoint"],
                 "model.json": MODEL_DIR / spec["model"],
                 "deck.csv": deck_file}
        files.update({name: ROOT / name for name in spec["loaders"]})
        files.update({name: ROOT / name for name in COMMON_FILES})
        for name, source in files.items():
            if not source.is_file():
                raise FileNotFoundError(source)
            destination = staging / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        with tarfile.open(target, "w:gz") as archive:
            for name in sorted(files):
                archive.add(staging / name, arcname=name, recursive=False)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build standalone A-S1 and A-S2 agent archives")
    parser.add_argument("--deck-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=sorted(MODELS), default=list(DEFAULT_MODELS))
    args = parser.parse_args(argv)
    for model_id in args.models:
        print(build_submission(model_id, args.deck_file, args.output_dir))


if __name__ == "__main__":
    main()
