"""Callable agent logic shared by the A-S1 and A-S2 submission packages."""

from ... import features, heuristic


def choose_action(model, observation):
    """Highest-scoring option for supported MAIN decisions, heuristic otherwise.

    The shared encoder supports only MAIN selections with one required choice
    and at least two legal options; every other decision uses Team A's frozen
    heuristic, which also returns a valid deck on the initial selection.
    """
    if not features.supports_observation(observation):
        return heuristic.agent(observation)
    scores = model.score_observation(observation)
    best = max(range(len(scores)), key=scores.__getitem__)
    return [best]
