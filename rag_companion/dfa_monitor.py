"""Online and offline LTLf monitoring via ltlf2dfa (requires MONA on PATH).

A trace is a sequence of steps; each step is the set of atoms true at that step.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Set
from enum import Enum
from functools import lru_cache

from ltlf2dfa.parser.ltlf import LTLfParser


class Verdict(Enum):
    SATISFIED = "satisfied"      # holds, whatever happens next
    HOLDING = "holding"          # holds if the trace stops now
    PENDING = "pending"          # fails if the trace stops now, can still recover
    VIOLATED = "violated"        # fails, whatever happens next

    @property
    def ok(self) -> bool:
        return self in (Verdict.SATISFIED, Verdict.HOLDING)


class DFA:
    def __init__(self, formula: str):
        dot = LTLfParser()(formula).to_dfa()
        if not isinstance(dot, str) or "digraph" not in dot:
            raise RuntimeError(f"DFA construction failed (is MONA on PATH?): {dot!r}")
        self.formula = formula
        self.init = int(re.search(r"init -> (\d+);", dot).group(1))
        accepting_line = re.search(r"shape = doublecircle\];([^\n]*)", dot).group(1)
        self.accepting = frozenset(map(int, re.findall(r"\d+", accepting_line)))

        self.edges: dict[int, list] = {}
        atoms: set[str] = set()
        for src, dst, label in re.findall(r'(\d+) -> (\d+) \[label="(.*?)"\];', dot):
            expr = label.replace("~", " not ").replace("&", " and ").replace("|", " or ")
            code = compile(expr.replace("true", "True").strip(), "<guard>", "eval")
            atoms.update(code.co_names)
            self.edges.setdefault(int(src), []).append((code, int(dst)))
        self.atoms = frozenset(atoms)

        rejecting = frozenset(self.edges) - self.accepting
        self.can_accept = self._backward_closure(self.accepting)
        self.can_reject = self._backward_closure(rejecting)

    def _backward_closure(self, targets: frozenset) -> frozenset:
        """States from which some state in `targets` is reachable."""
        seen = set(targets)
        while True:
            new = {s for s, es in self.edges.items()
                   if s not in seen and any(d in seen for _, d in es)}
            if not new:
                return frozenset(seen)
            seen |= new

    def step(self, state: int, true_atoms: Set[str]) -> int:
        for code, dst in self.edges[state]:
            env = {name: name in true_atoms for name in code.co_names}
            if eval(code, {"__builtins__": {}}, env):
                return dst
        raise RuntimeError(f"no transition from state {state}: {self.formula}")

    def verdict(self, state: int) -> Verdict:
        if state not in self.can_accept:
            return Verdict.VIOLATED
        if state not in self.can_reject:
            return Verdict.SATISFIED
        return Verdict.HOLDING if state in self.accepting else Verdict.PENDING


compile_dfa = lru_cache(maxsize=256)(DFA)


class Monitor:
    """Tracks several named properties over one trace."""

    def __init__(self, props: dict[str, str]):
        self.dfas = {name: compile_dfa(f) for name, f in props.items()}
        self.states = {name: d.init for name, d in self.dfas.items()}

    def _next(self, atoms: Set[str]) -> dict[str, int]:
        return {n: d.step(self.states[n], atoms) for n, d in self.dfas.items()}

    def would_violate(self, atoms: Set[str]) -> list[str]:
        """Properties this step would newly and irrecoverably break (no commit)."""
        return [n for n, q in self._next(atoms).items()
                if q not in self.dfas[n].can_accept
                and self.states[n] in self.dfas[n].can_accept]

    def step(self, atoms: Set[str]) -> dict[str, Verdict]:
        self.states = self._next(atoms)
        return self.verdicts()

    def verdicts(self) -> dict[str, Verdict]:
        return {n: d.verdict(self.states[n]) for n, d in self.dfas.items()}


def check(formula: str, trace: Iterable[Set[str]]) -> tuple[bool, int | None]:
    """(holds, index of the step where it became unrecoverable, if any)."""
    dfa = compile_dfa(formula)
    state = dfa.init
    for i, atoms in enumerate(trace):
        state = dfa.step(state, atoms)
        if state not in dfa.can_accept:
            return False, i
    return state in dfa.accepting, None