"""Commands for the Team B imitation workbench."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from .replays import DATA_SOURCES, extract, make_fixtures


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def smoke(output):
    from .packaging import package
    from .training import train

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as folder:
        stage = Path(folder)
        replays = stage / "fixtures"
        make_fixtures(replays)
        dataset = stage / "decisions.jsonl"
        audit = extract([replays], dataset, source="smoke")
        write_json(output / "extraction.json", audit)
        metrics = train(dataset, output, device_name="cpu")
        deck = stage / "fixture_deck.csv"
        deck.write_text("801\n" * 60, encoding="utf-8")
        checks = {}
        for architecture in metrics["models"]:
            manifest = package(
                deck, output / f"{architecture}.npz", stage / f"{architecture}.tar.gz", fixture=True,
            )
            checks[architecture] = manifest["offline_preflight"]
        write_json(output / "callback_checks.json", checks)
    return {
        "source": "smoke",
        "episodes": audit["counts"]["episodes_written"],
        "decisions": audit["counts"]["written_decisions"],
        "test": {name: data["test"] for name, data in metrics["models"].items()},
        "test_references": metrics["test_references"],
        "standalone_checks": checks,
        "results_folder": str(output),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    quick = commands.add_parser("smoke", help="Run extraction, training, and standalone checks on CPU fixtures.")
    quick.add_argument("--out", default="team_b/runs/smoke", type=Path)

    extraction = commands.add_parser("extract", help="Audit and convert CABT replay JSON, JSON.GZ or ZIP.")
    extraction.add_argument("replays", nargs="+", type=Path)
    extraction.add_argument("--source", choices=DATA_SOURCES, required=True)
    extraction.add_argument("--source-ref", help="Dataset URL, version, or Team B collection reference.")
    extraction.add_argument("--out", type=Path, required=True)
    extraction.add_argument("--max-episodes", type=int)
    extraction.add_argument("--player", type=int, choices=(0, 1))

    learning = commands.add_parser("train", help="Train and export both architectures with the same episode split.")
    learning.add_argument("--dataset", type=Path, required=True)
    learning.add_argument("--out", type=Path, required=True)
    learning.add_argument("--epochs", type=int, default=12)
    learning.add_argument("--batch-size", type=int, default=96)
    learning.add_argument("--learning-rate", type=float, default=0.004)
    learning.add_argument("--seed", type=int, default=266)
    learning.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")

    collection = commands.add_parser("collect", help="Record actual CABT v2 demonstrations with a local teacher.")
    collection.add_argument("--deck", type=Path, required=True)
    collection.add_argument("--out", type=Path, required=True)
    collection.add_argument("--matches", type=int, default=12)
    collection.add_argument("--demonstrator", default="starter")
    collection.add_argument("--opponent", default="first")
    collection.add_argument("--seed", type=int, default=266)

    evaluation = commands.add_parser("evaluate", help="Compare candidate policies against a fixed CABT opponent.")
    evaluation.add_argument("--deck", type=Path, required=True)
    evaluation.add_argument("--opponent-deck", type=Path)
    evaluation.add_argument("--candidate", action="append", default=[])
    evaluation.add_argument("--opponent", default="starter")
    evaluation.add_argument("--matches", type=int, default=12)
    evaluation.add_argument("--seed", type=int, default=266)
    evaluation.add_argument("--out", type=Path, required=True)

    build = commands.add_parser("pack", help="Preflight a real-data checkpoint and create a Kaggle .tar.gz.")
    build.add_argument("--deck", type=Path, required=True)
    build.add_argument("--checkpoint", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    try:
        if args.command == "smoke":
            result = smoke(args.out)
        elif args.command == "extract":
            result = extract(
                args.replays, args.out, args.source, args.max_episodes, args.player, source_ref=args.source_ref,
            )
            write_json(args.out.with_suffix(".manifest.json"), result)
            result = {key: value for key, value in result.items() if key != "episode_files"}
        elif args.command == "train":
            from .training import train

            report = train(args.dataset, args.out, args.epochs, args.batch_size, args.learning_rate, args.seed, args.device)
            result = {
                "device": report["device"],
                "source": report["source"],
                "split": report["data_split"],
                "test": {name: model["test"] for name, model in report["models"].items()},
                "exported_test": {name: model["exported_test"] for name, model in report["models"].items()},
            }
        elif args.command == "collect":
            from .simulate import collect

            report = collect(args.deck, args.out, args.matches, args.demonstrator, args.opponent, args.seed)
            result = {"episodes_saved": len(report["episodes"]), "attempted": len(report["matches"]), "out": str(args.out)}
        elif args.command == "evaluate":
            from .simulate import compare

            result = compare(
                args.deck, args.opponent_deck or args.deck, args.candidate or ["starter"],
                args.opponent, args.matches, args.seed, args.out,
            )
        else:
            from .packaging import package

            result = package(args.deck, args.checkpoint, args.out)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{args.command}: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
