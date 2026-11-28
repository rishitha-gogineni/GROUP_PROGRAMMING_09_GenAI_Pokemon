"""Assemble and preflight a standalone submission archive."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import subprocess
import sys
import tarfile

from .agent import load_weights, read_deck
from .replays import DATA_SOURCES, file_digest


MAX_ARCHIVE_BYTES = 197.7 * 1024**2
RUNTIME_MODULES = ("__init__.py", "agent.py", "features.py")
PREFLIGHT_CODE = """
import sys
from pathlib import Path

entry = Path(sys.argv[1])
namespace = {}
exec(compile(entry.read_text(), str(entry), "exec"), namespace)
agent = [value for value in namespace.values() if callable(value)][-1]
config = {"__raw_path__": str(entry)}
deck = agent({"select": None, "current": None}, config)
assert deck == [int(line) for line in (entry.parent / "deck.csv").read_text().splitlines()]
assert len(deck) == 60
state = {"yourIndex": 1, "players": [{}, {}], "turn": 4}
options = [{"type": 13, "attackId": 201}, {"type": 14}, {"type": 8}]
for minimum, maximum, size in [(1, 1, 2), (1, 1, 3), (0, 0, 0), (1, 2, 3), (2, 2, 3)]:
    select = {"option": options[:size], "minCount": minimum, "maxCount": maximum}
    result = agent({"select": select, "current": state}, config)
    assert minimum <= len(result) <= maximum
    assert len(set(result)) == len(result)
    assert all(type(index) is int and 0 <= index < size for index in result)
print("Deck and all five example menus passed the standalone callback preflight.")
"""


def package(deck_path, checkpoint, output, *, fixture=False):
    deck = read_deck(deck_path)
    weights = load_weights(checkpoint)
    if weights.source not in DATA_SOURCES or (weights.source == "smoke" and not fixture):
        raise ValueError("Submission packages require a model trained on actual replays or own-team demonstrations.")
    output = Path(output).resolve()
    if not output.name.endswith(".tar.gz"):
        raise ValueError("Use a .tar.gz output filename.")
    output.parent.mkdir(parents=True, exist_ok=True)
    module_root = Path(__file__).resolve().parent
    entry = module_root / "kaggle_main.py"
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory)
        stage = temporary / "agent"
        runtime = stage / "team9_srinidhi_bc"
        runtime.mkdir(parents=True)
        for name in RUNTIME_MODULES:
            shutil.copyfile(module_root / name, runtime / name)
        shutil.copyfile(entry, stage / "main.py")
        shutil.copyfile(checkpoint, stage / "model.npz")
        (stage / "deck.csv").write_text("".join(f"{card}\n" for card in deck), encoding="utf-8")

        preflight = subprocess.run(
            [sys.executable, "-I", "-B", "-c", PREFLIGHT_CODE, str(stage / "main.py")],
            cwd=temporary, capture_output=True, text=True, timeout=60, check=False,
        )
        if preflight.returncode:
            raise ValueError("Standalone callback failed: " + preflight.stderr.strip())
        archive = temporary / "archive.tar.gz"
        names = []
        with tarfile.open(archive, "w:gz") as tar:
            for item in sorted(stage.rglob("*")):
                if item.is_file():
                    name = item.relative_to(stage).as_posix()
                    tar.add(item, arcname=name)
                    names.append(name)
        if archive.stat().st_size > MAX_ARCHIVE_BYTES:
            raise ValueError("The archive exceeds Kaggle's 197.7 MiB limit.")
        archive.replace(output)

    manifest = {
        "architecture": weights.architecture,
        "training_source": weights.source,
        "archive": output.name,
        "archive_sha256": file_digest(output),
        "archive_bytes": output.stat().st_size,
        "checkpoint_sha256": file_digest(checkpoint),
        "input_deck_sha256": file_digest(deck_path),
        "root_members_and_runtime": names,
        "offline_preflight": preflight.stdout.strip(),
        "official_validation": "pending Kaggle self-play",
    }
    output.with_name(output.name + ".json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
