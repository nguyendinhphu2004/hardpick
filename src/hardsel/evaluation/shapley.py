"""Exact Shapley values, leave-one-out and greedy forward selection over committee subsets (E4N).

v(S) is any set function (e.g. lift@1000 of the committee score of subset S under H_ref);
v(empty) is the random reference (lift = 1 by convention).
"""
from __future__ import annotations

import math
from itertools import combinations, permutations
from typing import Callable, Hashable, Sequence

Value = Callable[[frozenset], float]


def all_subsets(members: Sequence[Hashable], min_size: int = 1) -> list[frozenset]:
    return [frozenset(c) for r in range(min_size, len(members) + 1) for c in combinations(members, r)]


def shapley(members: Sequence[Hashable], v: Value) -> dict:
    cache: dict[frozenset, float] = {}

    def val(s: frozenset) -> float:
        if s not in cache:
            cache[s] = v(s)
        return cache[s]

    phi = {m: 0.0 for m in members}
    perms = list(permutations(members))
    for order in perms:
        s: frozenset = frozenset()
        for m in order:
            phi[m] += val(s | {m}) - val(s)
            s = s | {m}
    return {m: phi[m] / math.factorial(len(members)) for m in members}


def leave_one_out(members: Sequence[Hashable], v: Value) -> dict:
    full = frozenset(members)
    vf = v(full)
    return {m: vf - v(full - {m}) for m in members}


def forward_selection(members: Sequence[Hashable], v: Value) -> list[tuple[Hashable, float]]:
    chosen: frozenset = frozenset()
    path = []
    remaining = list(members)
    while remaining:
        best = max(remaining, key=lambda m: v(chosen | {m}))
        chosen = chosen | {best}
        remaining.remove(best)
        path.append((best, v(chosen)))
    return path
