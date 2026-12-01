"""Convert CABT episode logs to supervision from pre-decision observations."""

from collections import Counter
from collections.abc import Mapping
from hashlib import file_digest as digest_file, sha256
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile
import gzip
import json
import zipfile

from .features import FEATURE_SCHEMA, candidate_features, read_menu, valid_choice


DATA_SOURCES = ("kaggle-replay", "team-b-demonstration", "smoke")
FAILED_STATUSES = {"ERROR", "INVALID", "TIMEOUT"}


def file_digest(path):
    with Path(path).open("rb") as source:
        return digest_file(source, "sha256").hexdigest()


def replay_files(paths):
    for path in map(Path, paths):
        if path.is_dir():
            yield from (
                item for item in sorted(path.rglob("*"))
                if item.is_file() and item.name.lower().endswith((".json", ".json.gz", ".zip"))
            )
        elif path.is_file():
            yield path
        else:
            raise FileNotFoundError(path)


def replay_payloads(paths):
    """Read one episode at a time, including raw or gzip JSON entries in a ZIP."""
    for path in replay_files(paths):
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                for entry in sorted(archive.namelist()):
                    if not entry.lower().endswith((".json", ".json.gz")):
                        continue
                    with archive.open(entry) as contents:
                        if entry.lower().endswith(".gz"):
                            with gzip.GzipFile(fileobj=contents) as decompressed:
                                yield f"{path.name}/{entry}", decompressed.read()
                        else:
                            yield f"{path.name}/{entry}", contents.read()
        elif path.name.lower().endswith(".json.gz"):
            with gzip.open(path, "rb") as contents:
                yield path.name, contents.read()
        elif path.suffix.lower() == ".json":
            yield path.name, path.read_bytes()
        else:
            raise ValueError(f"Expected a JSON replay, JSON.GZ replay, ZIP, or directory: {path}")


def episode_id(episode, steps):
    info = episode.get("info")
    if not isinstance(info, Mapping):
        info = {}
    for value in (info.get("EpisodeId"), info.get("episodeId"), episode.get("episodeId"), episode.get("id")):
        if type(value) in (str, int) and str(value).strip():
            return str(value).strip()
    stable_steps = json.dumps(steps, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + sha256(stable_steps).hexdigest()


def decisions(steps, match_id, source, audit, player=None):
    """Kaggle stores the action answering steps[i]'s menu in steps[i + 1]."""
    for step, (before, after) in enumerate(pairwise(steps)):
        if (
            not isinstance(before, list) or len(before) != 2
            or not isinstance(after, list) or len(after) != 2
            or not all(isinstance(seat, Mapping) for seat in before + after)
        ):
            audit["bad_step_shape"] += 1
            continue

        for seat in (range(2) if player is None else (player,)):
            entry = before[seat]
            if entry.get("status") != "ACTIVE":
                continue
            observation = entry.get("observation")
            if not isinstance(observation, Mapping):
                audit["bad_observation"] += 1
                continue
            try:
                menu = read_menu(observation)
            except ValueError:
                audit["bad_menu"] += 1
                continue
            if menu is None:
                audit["deck_requests_skipped"] += 1
                continue
            if not menu.rankable:
                audit["forced_or_other_cardinality_skipped"] += 1
                continue

            response = after[seat]
            action = response.get("action")
            if isinstance(action, Mapping):
                action = action.get("action")
            if response.get("status") in FAILED_STATUSES or not valid_choice(menu, action):
                audit["invalid_labels_skipped"] += 1
                continue

            current = observation.get("current")
            if not isinstance(current, Mapping) or current.get("yourIndex") != seat:
                audit["perspective_mismatches_skipped"] += 1
                continue
            try:
                features = candidate_features(observation, menu)
            except (TypeError, ValueError, OverflowError):
                audit["bad_observation"] += 1
                continue

            audit["written_decisions"] += 1
            yield {
                "feature_schema": FEATURE_SCHEMA,
                "source": source,
                "episode_id": match_id,
                "step": step,
                "player": seat,
                "context": observation["select"].get("context"),
                "features": features.tolist(),
                "choice": action[0],
            }


def extract(paths, output, source, max_episodes=None, player=None, *, source_ref=None):
    if source not in DATA_SOURCES:
        raise ValueError(f"Use one of the supported sources: {', '.join(DATA_SOURCES)}.")
    if max_episodes is not None and max_episodes < 1:
        raise ValueError("The episode limit must be positive.")
    if player is not None and (type(player) is not int or player not in (0, 1)):
        raise ValueError("A player filter must be seat 0 or 1.")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    audit = Counter()
    seen = set()
    successful_files = []
    demonstrators = Counter()
    example_decision = None
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for name, payload in replay_payloads(paths):
                audit["files_examined"] += 1
                try:
                    episode = json.loads(payload)
                except (UnicodeError, json.JSONDecodeError):
                    audit["unreadable_json"] += 1
                    continue
                steps = episode.get("steps") if isinstance(episode, Mapping) else None
                if not isinstance(steps, list) or len(steps) < 2:
                    audit["files_without_episode_steps"] += 1
                    continue
                configuration = episode.get("configuration")
                version = configuration.get("version") if isinstance(configuration, Mapping) else None
                if episode.get("name") not in (None, "cabt") or version not in (None, 2, "2"):
                    audit["unsupported_environment_skipped"] += 1
                    continue
                info = episode.get("info")
                if not isinstance(info, Mapping):
                    info = {}
                declared = info.get("bc_data_source")
                if declared is not None and declared != source:
                    raise ValueError(f"{name} declares source {declared!r}, but extraction requested {source!r}.")
                episode_player = player
                if source == "team-b-demonstration":
                    teacher_seat = info.get("demonstrator_seat", player)
                    if type(teacher_seat) is not int or teacher_seat not in (0, 1):
                        raise ValueError(f"{name} needs a valid demonstrator_seat or an explicit --player filter.")
                    if player is not None and player != teacher_seat:
                        raise ValueError(f"{name} records demonstrator seat {teacher_seat}, but --player is {player}.")
                    episode_player = teacher_seat
                match_id = episode_id(episode, steps)
                if match_id in seen:
                    audit["duplicate_episodes_skipped"] += 1
                    continue
                seen.add(match_id)
                previous_count = audit["written_decisions"]
                for row in decisions(steps, match_id, source, audit, episode_player):
                    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                    if example_decision is None:
                        example_decision = {
                            "episode_file": name,
                            "episode_id": match_id,
                            "observation_step": row["step"],
                            "action_step": row["step"] + 1,
                            "player": row["player"],
                            "legal_option_count": len(row["features"]),
                            "selected_index": row["choice"],
                        }
                if audit["written_decisions"] == previous_count:
                    audit["episodes_without_valid_labels"] += 1
                    continue
                successful_files.append(name)
                audit["episodes_written"] += 1
                demonstrator = info.get("demonstrator")
                if source == "team-b-demonstration" and isinstance(demonstrator, str) and demonstrator:
                    demonstrators[demonstrator] += 1
                if max_episodes is not None and audit["episodes_written"] >= max_episodes:
                    break

            if not audit["written_decisions"]:
                raise ValueError(f"No supported CABT single-select decisions found. Audit: {dict(audit)}")
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    return {
        "source": source,
        "source_ref": source_ref,
        "feature_schema": FEATURE_SCHEMA,
        "player_filter": player,
        "counts": dict(audit),
        "demonstrator_episodes": dict(demonstrators),
        "episode_files": successful_files,
        "example_decision": example_decision,
        "dataset_sha256": file_digest(output),
    }


def make_fixtures(destination, episodes=24, decisions_per_episode=24, seed=266):
    """Create deterministic contract fixtures without using competition data."""
    import random

    if episodes < 1 or decisions_per_episode < 1:
        raise ValueError("Fixture episode and decision counts must be positive.")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    for match in range(episodes):
        initial = {
            "status": "ACTIVE",
            "observation": {"current": None, "select": None},
            "action": None,
        }
        steps = [[dict(initial), dict(initial)]]
        pending = [[801] * 60, [801] * 60]
        for move in range(decisions_per_episode):
            seat = (move // 2 + match) % 2
            active_hp = rng.choice((20, 60, 110, 180))
            opposing_hp = rng.choice((20, 70, 150))
            own = {"active": [{"hp": active_hp, "maxHp": 180, "energies": [1, 1]}], "handCount": 5}
            opposing = {"active": [{"hp": opposing_hp, "maxHp": 150, "energies": [2]}], "handCount": 4}
            players = [own, opposing] if seat == 0 else [opposing, own]
            options = [{"type": 13, "attackId": 201}, {"type": 14}, {"type": 12}]
            if move % 3:
                options.append({"type": 8, "area": 2, "index": 0, "inPlayArea": 4, "inPlayIndex": 0})
            rng.shuffle(options)
            preferred = 13 if opposing_hp < 100 else 12 if active_hp < 80 else 14
            label = next(index for index, option in enumerate(options) if option["type"] == preferred)
            observation = {
                "current": {"yourIndex": seat, "turn": move + 1, "players": players},
                "select": {"context": 1, "minCount": 1, "maxCount": 1, "option": options},
            }
            frame = [
                {"status": "INACTIVE", "observation": {}, "action": pending[index]}
                for index in range(2)
            ]
            frame[seat].update(status="ACTIVE", observation=observation)
            steps.append(frame)
            pending = [None, None]
            pending[seat] = {"action": [label]} if move % 4 == 0 else [label]
        steps.append([{"status": "DONE", "observation": {}, "action": action} for action in pending])
        episode = {
            "name": "cabt",
            "configuration": {"version": 2},
            "info": {"EpisodeId": f"smoke-{seed}-{match:03}", "bc_data_source": "smoke"},
            "steps": steps,
        }
        path = destination / f"fixture_{match:03}.json"
        path.write_text(json.dumps(episode, separators=(",", ":")), encoding="utf-8")
