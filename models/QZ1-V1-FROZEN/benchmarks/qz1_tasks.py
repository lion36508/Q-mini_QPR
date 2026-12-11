# SPDX-License-Identifier: Apache-2.0
"""Seeded synthetic associative-recall and algorithmic-state tasks.

These generators define data and exact targets; they do not train or evaluate a
model automatically. Results from these tasks are empirical benchmark results,
not proofs about TC0/NC1 or general reasoning ability.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import random
from typing import Iterable, Sequence

IGNORE_INDEX = -100
BIND_TOKEN_ID = 0
QUERY_TOKEN_ID = 1
KEY_TOKEN_START = 2


def _positive_int(value: object, *, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _seed_value(seed: object) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if seed < 0:
        raise ValueError("seed cannot be negative")
    return seed


@dataclass(frozen=True, slots=True)
class MqarExample:
    """One multi-query associative-recall example with a causal-LM target."""

    prompt_ids: tuple[int, ...]
    training_input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    write_pairs: tuple[tuple[int, int], ...]
    query_key: int
    expected_value: int
    expected_value_token_id: int
    query_was_overwritten: bool
    vocab_size: int


def make_mqar_example(
    *,
    n_bindings: int = 32,
    key_vocab: int = 64,
    value_vocab: int = 64,
    seed: int = 0,
    ensure_query_overwrite: bool = True,
) -> MqarExample:
    """Create a key/value stream whose query asks for the most recent value.

    Token format:
      BIND, key-token, value-token, ... , QUERY, key-token

    The training sequence appends the expected value token. Labels are
    IGNORE_INDEX over the prompt and the exact value token at the final slot,
    matching a shifted causal-language-model loss.

    When ensure_query_overwrite=True, the queried key is written at least twice
    and its final value differs from the previous value. This avoids testing
    only first-write recall.
    """
    n = _positive_int(n_bindings, name="n_bindings")
    keys = _positive_int(key_vocab, name="key_vocab")
    values = _positive_int(value_vocab, name="value_vocab")
    seed = _seed_value(seed)
    if not isinstance(ensure_query_overwrite, bool):
        raise TypeError("ensure_query_overwrite must be a boolean")
    if ensure_query_overwrite and n < 2:
        raise ValueError("at least two bindings are required to test overwrite")
    if ensure_query_overwrite and values < 2:
        raise ValueError("value_vocab must be at least 2 to force a changed value")

    rng = random.Random(seed)
    pairs: list[tuple[int, int]] = []
    writes_before_final = n - 1 if ensure_query_overwrite else n
    for _ in range(writes_before_final):
        pairs.append((rng.randrange(keys), rng.randrange(values)))

    latest: dict[int, int] = {}
    for key, value in pairs:
        latest[key] = value

    if ensure_query_overwrite:
        query_key = rng.choice(tuple(latest))
        previous = latest[query_key]
        replacement = rng.randrange(values - 1)
        if replacement >= previous:
            replacement += 1
        pairs.append((query_key, replacement))
        latest[query_key] = replacement
    else:
        query_key = rng.choice(tuple(latest))

    key_start = KEY_TOKEN_START
    value_start = key_start + keys
    prompt: list[int] = []
    for key, value in pairs:
        prompt.extend((BIND_TOKEN_ID, key_start + key, value_start + value))
    prompt.extend((QUERY_TOKEN_ID, key_start + query_key))

    target_value = latest[query_key]
    target_token = value_start + target_value
    training_ids = tuple(prompt + [target_token])
    labels = (IGNORE_INDEX,) * len(prompt) + (target_token,)
    query_was_overwritten = sum(1 for key, _ in pairs if key == query_key) > 1

    return MqarExample(
        prompt_ids=tuple(prompt),
        training_input_ids=training_ids,
        labels=labels,
        write_pairs=tuple(pairs),
        query_key=query_key,
        expected_value=target_value,
        expected_value_token_id=target_token,
        query_was_overwritten=query_was_overwritten,
        vocab_size=value_start + values,
    )


def make_mqar_dataset(
    count: int,
    *,
    n_bindings: int = 32,
    key_vocab: int = 64,
    value_vocab: int = 64,
    seed: int = 0,
    ensure_query_overwrite: bool = True,
) -> tuple[MqarExample, ...]:
    """Build a deterministic dataset with independent per-example RNG seeds."""
    count = _positive_int(count, name="count")
    rng = random.Random(_seed_value(seed))
    return tuple(
        make_mqar_example(
            n_bindings=n_bindings,
            key_vocab=key_vocab,
            value_vocab=value_vocab,
            seed=rng.getrandbits(64),
            ensure_query_overwrite=ensure_query_overwrite,
        )
        for _ in range(count)
    )


@dataclass(frozen=True, slots=True)
class ModularCountExample:
    """A sequence of binary symbols and its exact sum modulo a fixed modulus."""

    symbols: tuple[int, ...]
    modulus: int
    residue: int


def make_modular_count_example(
    *,
    length: int,
    modulus: int,
    seed: int = 0,
) -> ModularCountExample:
    """Generate bits and the residue of their Hamming weight.

    Parity is modulus=2; mod-3 counting is modulus=3. These are empirical
    recurrent-state probes only; both functions are in TC0 under standard
    threshold-circuit definitions.
    """
    length = _positive_int(length, name="length", minimum=0)
    modulus = _positive_int(modulus, name="modulus", minimum=2)
    rng = random.Random(_seed_value(seed))
    symbols = tuple(rng.randrange(2) for _ in range(length))
    return ModularCountExample(
        symbols=symbols,
        modulus=modulus,
        residue=sum(symbols) % modulus,
    )


def make_parity_example(*, length: int, seed: int = 0) -> ModularCountExample:
    """Generate a parity example (sum(bits) modulo 2)."""
    return make_modular_count_example(length=length, modulus=2, seed=seed)


_S5_ELEMENTS = tuple(permutations(range(5)))
_S5_INDEX = {element: index for index, element in enumerate(_S5_ELEMENTS)}
_S5_IDENTITY = (0, 1, 2, 3, 4)


def compose_s5(left: Sequence[int], right: Sequence[int]) -> tuple[int, ...]:
    """Return left composed with right: (left o right)[i] = left[right[i]]."""
    if len(left) != 5 or len(right) != 5:
        raise ValueError("S5 permutations must each contain five elements")
    a, b = tuple(left), tuple(right)
    if set(a) != set(range(5)) or set(b) != set(range(5)):
        raise ValueError("each input must be a permutation of range(5)")
    return tuple(a[b[index]] for index in range(5))


@dataclass(frozen=True, slots=True)
class S5CompositionExample:
    """A sequence of S5 element IDs and the ID of their ordered product."""

    element_ids: tuple[int, ...]
    target_element_id: int
    target_permutation: tuple[int, ...]


def make_s5_composition_example(
    *,
    length: int,
    seed: int = 0,
) -> S5CompositionExample:
    """Generate an ordered S5 product task using a fixed lexicographic encoding."""
    length = _positive_int(length, name="length", minimum=0)
    rng = random.Random(_seed_value(seed))
    element_ids = tuple(rng.randrange(len(_S5_ELEMENTS)) for _ in range(length))
    product = _S5_IDENTITY
    for element_id in element_ids:
        product = compose_s5(product, _S5_ELEMENTS[element_id])
    return S5CompositionExample(
        element_ids=element_ids,
        target_element_id=_S5_INDEX[product],
        target_permutation=product,
    )


@dataclass(frozen=True, slots=True)
class MqarMetrics:
    total: int
    exact_matches: int
    accuracy: float
    overwrite_total: int
    overwrite_exact_matches: int
    overwrite_accuracy: float | None


def score_mqar(
    examples: Sequence[MqarExample],
    predictions: Iterable[int],
) -> MqarMetrics:
    """Score exact next-value predictions, including the overwritten-query slice."""
    predicted = tuple(predictions)
    if len(examples) == 0:
        raise ValueError("examples cannot be empty")
    if len(predicted) != len(examples):
        raise ValueError("predictions and examples must have equal length")
    for index, value in enumerate(predicted):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"predictions[{index}] must be an integer token ID")

    correct = [
        prediction == example.expected_value_token_id
        for example, prediction in zip(examples, predicted)
    ]
    total_correct = sum(correct)
    overwritten = [
        index for index, example in enumerate(examples) if example.query_was_overwritten
    ]
    overwrite_correct = sum(correct[index] for index in overwritten)
    overwrite_accuracy = (
        overwrite_correct / len(overwritten) if overwritten else None
    )
    return MqarMetrics(
        total=len(examples),
        exact_matches=total_correct,
        accuracy=total_correct / len(examples),
        overwrite_total=len(overwritten),
        overwrite_exact_matches=overwrite_correct,
        overwrite_accuracy=overwrite_accuracy,
    )
