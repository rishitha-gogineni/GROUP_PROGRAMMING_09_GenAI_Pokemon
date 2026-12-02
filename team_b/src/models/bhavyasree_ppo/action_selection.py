"""Legal-action selection for Bhavya's PPO agents."""

from __future__ import annotations

import torch

from .state_encoder import encode_options, encode_state


def _unordered_response_log_probability(logits, response):
    """Compute the probability of an unordered selection tractably.

    The simulator samples options without replacement, but the final response
    is an unordered list. Dynamic programming sums the probabilities of all
    valid orderings without enumerating factorially many permutations.
    """
    if torch.is_tensor(response):
        selected_indices = [int(i) for i in response.tolist()]
    else:
        selected_indices = [int(i) for i in response]

    k = len(selected_indices)

    if k == 0:
        return logits.new_zeros(())

    probabilities = torch.softmax(logits, dim=-1)

    selected_probabilities = probabilities[
        torch.tensor(
            selected_indices,
            dtype=torch.long,
            device=logits.device,
        )
    ]

    total_probability = probabilities.sum()
    number_of_masks = 1 << k

    dynamic_program = [
        logits.new_zeros(())
        for _ in range(number_of_masks)
    ]
    dynamic_program[0] = logits.new_ones(())

    for mask in range(number_of_masks):
        if mask == number_of_masks - 1:
            continue

        used_probability = logits.new_zeros(())

        for j in range(k):
            if mask & (1 << j):
                used_probability = (
                    used_probability + selected_probabilities[j]
                )

        denominator = total_probability - used_probability

        for j in range(k):
            if not (mask & (1 << j)):
                next_mask = mask | (1 << j)

                dynamic_program[next_mask] = (
                    dynamic_program[next_mask]
                    + dynamic_program[mask]
                    * selected_probabilities[j]
                    / denominator
                )

    final_probability = dynamic_program[-1].clamp_min(
        torch.finfo(logits.dtype).tiny
    )

    return torch.log(final_probability)


def choose_action(model, observation, deterministic=False):
    """Select legal option indices.

    Returns:
        response: list[int]
        log_probability: tensor
        value: tensor
        logits: tensor
    """
    select = observation.get("select")

    if select is None:
        raise ValueError("Deck phase has no selectable options.")

    options = select.get("option") or []

    if not options:
        raise ValueError("No legal options were provided.")

    state = torch.tensor(
        [encode_state(observation)],
        dtype=torch.float32,
    )

    option_vectors = torch.tensor(
        [encode_options(observation)],
        dtype=torch.float32,
    )

    logits, value = model(state, option_vectors)

    logits = logits.squeeze(0)
    value = value.squeeze(0)

    minimum = int(select.get("minCount", 1))
    maximum = int(select.get("maxCount", 1))

    number_to_select = min(maximum, len(options))

    if number_to_select < minimum:
        raise ValueError(
            f"Cannot select {minimum} options from {len(options)} candidates."
        )

    if deterministic:
        selected = torch.topk(
            logits,
            k=number_to_select,
        ).indices

        # Deterministic evaluation does not need PPO probabilities.
        selected_log_probability = torch.zeros(
            (),
            dtype=logits.dtype,
            device=logits.device,
        )

    else:
        probabilities = torch.softmax(logits, dim=-1)

        selected = torch.multinomial(
            probabilities,
            num_samples=number_to_select,
            replacement=False,
        )

        selected_log_probability = _unordered_response_log_probability(
            logits,
            selected,
        )

    selected_indices = sorted(
        int(index) for index in selected.tolist()
    )

    return (
        selected_indices,
        selected_log_probability,
        value,
        logits,
    )
