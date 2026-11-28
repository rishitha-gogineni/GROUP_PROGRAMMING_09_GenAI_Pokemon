"""Shared CABT menu and candidate features for training and inference."""

from collections.abc import Mapping
from dataclasses import dataclass
from zlib import crc32

import numpy as np


LEGACY_FEATURE_SCHEMA = "cabt-bc-v1"
FEATURE_SCHEMA = "cabt-bc-v2"
FEATURE_SCHEMAS = (LEGACY_FEATURE_SCHEMA, FEATURE_SCHEMA)
CABT_PLAY = 7
CABT_HAND = 2
CATEGORY_WIDTH = 128
OPTION_KIND_COUNT = 18
BOARD_WIDTH = 4
STATE_WIDTH = 29
ACTION_WIDTH = 12
FEATURE_WIDTH = STATE_WIDTH + ACTION_WIDTH + OPTION_KIND_COUNT * BOARD_WIDTH + CATEGORY_WIDTH


@dataclass(frozen=True)
class Menu:
    options: list
    minimum: int
    maximum: int

    @property
    def rankable(self):
        return self.minimum == self.maximum == 1 and len(self.options) > 1


def read_menu(observation):
    """Read the documented menu. A missing selection is the initial deck request."""
    selection = observation.get("select")
    if selection is None:
        return None
    if not isinstance(selection, Mapping):
        raise ValueError("CABT select must be an object or null.")
    options = selection.get("option")
    minimum = selection.get("minCount")
    maximum = selection.get("maxCount")
    if (
        not isinstance(options, list)
        or not all(isinstance(option, Mapping) for option in options)
        or type(minimum) is not int
        or type(maximum) is not int
        or not 0 <= minimum <= maximum <= len(options)
    ):
        raise ValueError("Invalid CABT options or selection counts.")
    return Menu(options, minimum, maximum)


def valid_choice(menu, action):
    return (
        isinstance(action, list)
        and menu.minimum <= len(action) <= menu.maximum
        and all(type(index) is int and 0 <= index < len(menu.options) for index in action)
        and len(set(action)) == len(action)
    )


def scaled(value, limit):
    if type(value) not in (int, float) or not np.isfinite(value):
        return 0.0
    return float(max(0, min(value, limit)) / limit)


def items(value):
    return value if isinstance(value, list) else []


def object_at(value, index):
    value = items(value)
    if type(index) is int and 0 <= index < len(value) and isinstance(value[index], Mapping):
        return value[index]
    return {}


def pokemon_features(card):
    return [
        float(bool(card)),
        scaled(card.get("hp"), 400),
        scaled(card.get("maxHp"), 400),
        scaled(len(items(card.get("energies"))), 10),
        float(card.get("appearThisTurn") is True),
    ]


def player_features(player):
    return pokemon_features(object_at(player.get("active"), 0)) + [
        scaled(len(items(player.get("bench"))), 8),
        scaled(player.get("handCount"), 20),
        scaled(len(items(player.get("prize"))), 6),
        scaled(player.get("deckCount"), 60),
        scaled(len(items(player.get("discard"))), 60),
        float(any(player.get(flag) is True for flag in ("poisoned", "burned", "asleep", "paralyzed", "confused"))),
    ]


def visible_option_card(actor, players, option, selection):
    """Resolve option targets only in visible areas of the acting player's observation."""
    owner = option.get("playerIndex")
    if type(owner) is not int or owner not in (0, 1):
        owner = actor
    player = players[owner]
    area = option.get("area")
    public_zone = {3: "discard", 4: "active", 5: "bench"}.get(area)
    if public_zone:
        cards = player.get(public_zone)
    elif owner == actor and area == CABT_HAND:
        cards = player.get("hand")
    elif owner == actor and area == 1:
        cards = selection.get("deck")
    else:
        cards = None
    return object_at(cards, option.get("index")), owner


def candidate_features(observation, menu=None, *, schema=FEATURE_SCHEMA):
    """Return one row per legal option in menu order with no replay or outcome metadata."""
    if schema not in FEATURE_SCHEMAS:
        raise ValueError(f"Unsupported feature schema: {schema}")
    if menu is None:
        menu = read_menu(observation)
    if menu is None:
        raise ValueError("The initial deck request has no gameplay features.")
    state = observation.get("current")
    if not isinstance(state, Mapping):
        raise ValueError("Missing CABT current board state.")
    actor = state.get("yourIndex")
    if type(actor) is not int or actor not in (0, 1):
        raise ValueError("CABT current.yourIndex must be 0 or 1.")
    players = [object_at(state.get("players"), index) for index in range(2)]
    own = player_features(players[actor])
    opponent = player_features(players[1 - actor])
    selection = observation["select"]
    state_values = own + opponent + [
        scaled(state.get("turn"), 40),
        scaled(state.get("turnActionCount"), 20),
        float(state.get("energyAttached") is True),
        float(state.get("supporterPlayed") is True),
        float(state.get("stadiumPlayed") is True),
        float(state.get("retreated") is True),
        scaled(len(menu.options), 30),
    ]
    result = np.zeros((len(menu.options), FEATURE_WIDTH), dtype=np.float32)
    result[:, :STATE_WIDTH] = state_values
    for position, option in enumerate(menu.options):
        # CABT PLAY identifies the acting player's hand card by index alone.
        if schema == FEATURE_SCHEMA and option.get("type") == CABT_PLAY and option.get("area") is None:
            option = {**option, "area": CABT_HAND}
        card, owner = visible_option_card(actor, players, option, selection)
        target_area = option.get("inPlayArea")
        target_zone = {4: "active", 5: "bench"}.get(target_area)
        target = object_at(players[actor].get(target_zone), option.get("inPlayIndex"))
        result[position, STATE_WIDTH:STATE_WIDTH + ACTION_WIDTH] = pokemon_features(card) + [
            scaled(option.get("number"), 12),
            scaled(option.get("count"), 12),
            float(owner == actor),
            float(owner != actor),
            scaled(target.get("hp"), 400),
            scaled(len(items(target.get("energies"))), 10),
            float(target_area == 4),
        ]

        # Context interactions let a linear ranker distinguish the same action on different boards.
        kind = option.get("type")
        kind_bucket = kind if type(kind) is int and 0 <= kind <= 16 else OPTION_KIND_COUNT - 1
        start = STATE_WIDTH + ACTION_WIDTH + kind_bucket * BOARD_WIDTH
        result[position, start:start + BOARD_WIDTH] = own[1], own[3], opponent[1], own[7]

        visible_id = option.get("cardId")
        if type(visible_id) is not int:
            visible_id = card.get("id")
        context = selection.get("context")
        tokens = [
            ("type", kind),
            ("context/type", context, kind),
            ("area/type", option.get("area"), kind),
            ("target/type", target_area, kind),
            ("card", visible_id),
            ("card/context", visible_id, context),
            ("attack", option.get("attackId")),
            ("condition", option.get("specialConditionType")),
        ]
        for token in tokens:
            if all(type(value) is int for value in token[1:]):
                key = "/".join(map(str, token)).encode()
                index = crc32(key) % CATEGORY_WIDTH
                result[position, FEATURE_WIDTH - CATEGORY_WIDTH + index] = 1.0
    return result
