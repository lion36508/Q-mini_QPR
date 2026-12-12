# SPDX-License-Identifier: Apache-2.0
"""Deterministic, local-only memory and algorithmic benchmark generators.

These functions produce tasks and trusted targets. They do not evaluate a
model and must not be described as evidence of learned recall or reasoning.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import random
from typing import Sequence


WRITE_MARKER = 0
QUERY_MARKER = 1
SEPARATOR = 2
END_MARKER = 3
DISTRACTOR_MARKER = 4
KEY_TOKEN_BASE = 16
VALUE_TOKEN_BASE = 4096
DISTRACTOR_TOKEN_BASE = 8192
S5_GENERATORS = 4


@dataclass(frozen=True)
class MQARExample:
    """Multi-query associative recall sample with exact target value IDs."""

    tokens: tuple[int, ...]
    query_positions: tuple[int, ...]
    query_keys: tuple[int, ...]
    target_value_ids: tuple[int, ...]
    metadata: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class AlgorithmicExample:
    """A finite-state sequence and one exact integer target."""

    tokens: tuple[int, ...]
    target: int
    task: str


def generate_mqar(
    *,
    count: int,
    seed: int,
    min_facts: int = 4,
    max_facts: int = 12,
    key_vocab: int = 64,
    value_vocab: int = 256,
    min_queries: int = 1,
    max_queries: int = 4,
    max_overwrites: int = 2,
    max_distractors: int = 8,
) -> tuple[MQARExample, ...]:
    """Generate deterministic multi-query key/value recall sequences.

    Layout:
      WRITE, KEY_BASE+key, VALUE_BASE+value, SEP
      DISTRACTOR, DISTRACTOR_BASE+payload, SEP
      QUERY, KEY_BASE+key, END

    Repeated writes update the oracle mapping. Queries are appended after the
    write/distractor stream, so every target is the latest value for that key.
    All vocab ranges are disjoint and recorded as module constants.
    """
    _positive_int(count, "count")
    _positive_int(key_vocab, "key_vocab")
    _positive_int(value_vocab, "value_vocab")
    _nonnegative_int(seed, "seed")
    _nonnegative_int(max_overwrites, "max_overwrites")
    _nonnegative_int(max_distractors, "max_distractors")
    for value, name in (
        (min_facts, "min_facts"), (max_facts, "max_facts"),
        (min_queries, "min_queries"), (max_queries, "max_queries"),
    ):
        _positive_int(value, name)
    if max_facts < min_facts:
        raise ValueError("require min_facts <= max_facts")
    if max_queries < min_queries:
        raise ValueError("require min_queries <= max_queries")
    if min_queries > min_facts:
        raise ValueError("min_queries cannot exceed min_facts; every sample must meet its query minimum")
    if max_facts > key_vocab:
        raise ValueError("key_vocab must be at least max_facts")
    rng = random.Random(seed)
    results: list[MQARExample] = []

    for _ in range(count):
        fact_count = rng.randint(min_facts, max_facts)
        keys = rng.sample(range(key_vocab), fact_count)
        oracle: dict[int, int] = {}
        stream: list[int] = []
        for key in keys:
            value = rng.randrange(value_vocab)
            oracle[key] = value
            stream.extend((
                WRITE_MARKER,
                KEY_TOKEN_BASE + key,
                VALUE_TOKEN_BASE + value,
                SEPARATOR,
            ))

        overwrite_count = rng.randint(0, max_overwrites)
        for _overwrite in range(overwrite_count):
            key = rng.choice(keys)
            value = rng.randrange(value_vocab)
            oracle[key] = value
            stream.extend((
                WRITE_MARKER,
                KEY_TOKEN_BASE + key,
                VALUE_TOKEN_BASE + value,
                SEPARATOR,
            ))

        distractor_count = rng.randint(0, max_distractors)
        for _distractor in range(distractor_count):
            stream.extend((
                DISTRACTOR_MARKER,
                DISTRACTOR_TOKEN_BASE + rng.randrange(4096),
                SEPARATOR,
            ))

        query_count = rng.randint(min_queries, min(max_queries, len(keys)))
        query_keys = rng.sample(keys, query_count)
        query_positions: list[int] = []
        targets: list[int] = []
        for key in query_keys:
            query_positions.append(len(stream))
            targets.append(oracle[key])
            stream.extend((QUERY_MARKER, KEY_TOKEN_BASE + key, END_MARKER))

        results.append(MQARExample(
            tokens=tuple(stream),
            query_positions=tuple(query_positions),
            query_keys=tuple(query_keys),
            target_value_ids=tuple(VALUE_TOKEN_BASE + value for value in targets),
            metadata=(
                ("facts", fact_count),
                ("overwrites", overwrite_count),
                ("distractors", distractor_count),
                ("queries", len(query_keys)),
                ("seed", seed),
                ("generator_version", 1),
            ),
        ))
    return tuple(results)


def generate_dynamic_overwrite(
    *,
    count: int,
    seed: int,
    min_overwrites: int = 2,
    max_overwrites: int = 8,
    distractors_per_write: int = 2,
    key_vocab: int = 32,
    value_vocab: int = 128,
    unrelated_facts: int = 2,
) -> tuple[MQARExample, ...]:
    """Generate overwrite plus unrelated-fact retention tasks.

    First write unrelated stable key/value pairs, then repeatedly overwrite
    one hot key with distractors between writes. Query the latest hot value
    and every older unrelated fact to expose destructive interference.
    """
    _positive_int(count, "count")
    _nonnegative_int(seed, "seed")
    _positive_int(key_vocab, "key_vocab")
    _positive_int(value_vocab, "value_vocab")
    _nonnegative_int(distractors_per_write, "distractors_per_write")
    _nonnegative_int(unrelated_facts, "unrelated_facts")
    _positive_int(min_overwrites, "min_overwrites")
    _positive_int(max_overwrites, "max_overwrites")
    if min_overwrites < 2:
        raise ValueError("require min_overwrites >= 2 for an overwrite task")
    if max_overwrites < min_overwrites:
        raise ValueError("require min_overwrites <= max_overwrites")
    if unrelated_facts + 1 > key_vocab:
        raise ValueError("key_vocab must exceed unrelated_facts by at least one")
    if min_overwrites >= 2 and value_vocab < 2:
        raise ValueError("value_vocab must be at least 2 to guarantee changed fact overwrites")
    rng = random.Random(seed)
    out: list[MQARExample] = []
    for _ in range(count):
        sampled_keys = rng.sample(range(key_vocab), unrelated_facts + 1)
        hot_key, *unrelated_keys = sampled_keys
        oracle: dict[int, int] = {}
        stream: list[int] = []

        for unrelated_key in unrelated_keys:
            value = rng.randrange(value_vocab)
            oracle[unrelated_key] = value
            stream.extend((
                WRITE_MARKER,
                KEY_TOKEN_BASE + unrelated_key,
                VALUE_TOKEN_BASE + value,
                SEPARATOR,
            ))

        writes = rng.randint(min_overwrites, max_overwrites)
        latest = -1
        written_values: list[int] = []
        for _index in range(writes):
            if latest < 0:
                latest = rng.randrange(value_vocab)
            else:
                # Sample from every value except the immediately previous one.
                latest = rng.randrange(value_vocab - 1)
                if latest >= written_values[-1]:
                    latest += 1
            written_values.append(latest)
            oracle[hot_key] = latest
            stream.extend((
                WRITE_MARKER,
                KEY_TOKEN_BASE + hot_key,
                VALUE_TOKEN_BASE + latest,
                SEPARATOR,
            ))
            for _d in range(distractors_per_write):
                stream.extend((
                    DISTRACTOR_MARKER,
                    DISTRACTOR_TOKEN_BASE + rng.randrange(4096),
                    SEPARATOR,
                ))

        query_keys = [hot_key, *unrelated_keys]
        query_positions: list[int] = []
        target_ids: list[int] = []
        for query_key in query_keys:
            query_positions.append(len(stream))
            target_ids.append(VALUE_TOKEN_BASE + oracle[query_key])
            stream.extend((QUERY_MARKER, KEY_TOKEN_BASE + query_key, END_MARKER))

        out.append(MQARExample(
            tokens=tuple(stream),
            query_positions=tuple(query_positions),
            query_keys=tuple(query_keys),
            target_value_ids=tuple(target_ids),
            metadata=(
                ("writes", writes),
                ("distractors_per_write", distractors_per_write),
                ("unrelated_facts", unrelated_facts),
                ("latest_value", latest),
                ("seed", seed),
                ("generator_version", 2),
            ),
        ))
    return tuple(out)


def parity_oracle(tokens: Sequence[int]) -> int:
    """Return XOR parity for a sequence containing only token IDs 0 and 1."""
    _binary_tokens(tokens)
    result = 0
    for token in tokens:
        result ^= token
    return result


def mod3_oracle(tokens: Sequence[int]) -> int:
    """Return the count of token ID 1 modulo 3 for a binary sequence."""
    _binary_tokens(tokens)
    return sum(1 for token in tokens if token == 1) % 3


def generate_algorithmic_examples(
    task: str,
    *,
    count: int,
    min_length: int,
    max_length: int,
    seed: int,
) -> tuple[AlgorithmicExample, ...]:
    """Generate deterministic parity, Mod-3 or S5 examples with exact targets.

    S5 uses adjacent-transposition generator tokens 0..3 over five positions.
    Composition is left-to-right function application: a new generator g is
    applied after the current product p, so p_next[i] = g[p[i]].
    Target IDs use lexicographically sorted permutations (0..119).
    """
    _positive_int(count, "count")
    _positive_int(min_length, "min_length")
    _positive_int(max_length, "max_length")
    _nonnegative_int(seed, "seed")
    if max_length < min_length:
        raise ValueError("max_length must be greater than or equal to min_length")
    if not isinstance(task, str):
        raise TypeError("task must be a string")
    normalized_task = task.strip().lower()
    if normalized_task not in {"parity", "mod3", "s5"}:
        raise ValueError("task must be one of: parity, mod3, s5")

    rng = random.Random(seed)
    s5_ids = {perm: index for index, perm in enumerate(permutations(range(5)))}
    examples: list[AlgorithmicExample] = []
    for _ in range(count):
        length = rng.randint(min_length, max_length)
        alphabet = 2 if normalized_task in {"parity", "mod3"} else S5_GENERATORS
        tokens = tuple(rng.randrange(alphabet) for _ in range(length))
        if normalized_task == "parity":
            target = parity_oracle(tokens)
        elif normalized_task == "mod3":
            target = mod3_oracle(tokens)
        else:
            current = tuple(range(5))
            for generator in tokens:
                transposition = list(range(5))
                transposition[generator], transposition[generator + 1] = (
                    transposition[generator + 1],
                    transposition[generator],
                )
                g = tuple(transposition)
                current = tuple(g[current[index]] for index in range(5))
            target = s5_ids[current]
        examples.append(AlgorithmicExample(tokens, target, normalized_task))
    return tuple(examples)


def _positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _nonnegative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _binary_tokens(tokens: Sequence[int]) -> None:
    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence):
        raise TypeError("tokens must be a sequence of binary token IDs")
    for token in tokens:
        if isinstance(token, bool) or not isinstance(token, int) or token not in (0, 1):
            raise ValueError("binary task tokens must contain only integer IDs 0 and 1")


__all__ = [
    "AlgorithmicExample",
    "MQARExample",
    "generate_mqar",
    "generate_dynamic_overwrite",
    "parity_oracle",
    "mod3_oracle",
    "generate_algorithmic_examples",
]
