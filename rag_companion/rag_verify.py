# rag_verify.py
import json
from itertools import groupby

from rag_companion.dfa_monitor import check
from rag_companion.ltl_atoms import (
    SEARCH_TOOLS,
    answer_atoms,
    call_atoms,
    docs_of,
    ids_of,
    is_tool_question,
)

SEARCH = SEARCH_TOOLS
MAX3 = ("!F(call_search & X(F(call_search & X(F(call_search & "
        "X(F(call_search)))))))")

PROPS = {
    "grounded":   "(!answer U hits) | G(!answer)",        # no answer without evidence
    "citations":  "G(!bad_citation)",                     # cite only retrieved docs
    # no abstention until at least one search (bm25, knn or hybrid) has run
    "fallback":   "(!abstain) U call_search | G(!abstain)",
    "budget":     MAX3,                                   # at most 3 searches
    "no_repeat":  "G(!repeated_call)",
    "terminates": "F(answer | abstain | tool_info)",
}

class Labeler:
    """Turns ADK events into sets of atoms. Use one instance per question."""
    def __init__(self):
        self.ids, self.calls = set(), set()
        self.tool_question = False

    def __call__(self, e):
        if e.partial:
            return
        if e.author == "user":
            text = "".join(
                p.text for p in (e.content.parts or [])
                if p.text and not p.thought
            ) if e.content else ""
            self.tool_question = is_tool_question(text)
            return
        for c in e.get_function_calls():
            if c.name in SEARCH:
                key = (c.name, json.dumps(c.args, sort_keys=True))
                yield call_atoms(c.name, repeated=key in self.calls)
                self.calls.add(key)
        for r in e.get_function_responses():
            if r.name in SEARCH:
                docs = docs_of(r.response)
                self.ids |= ids_of(docs)
                yield {"hits"} if docs else {"empty"}
        if e.is_final_response() and e.content and e.content.parts:
            text = "".join(p.text for p in e.content.parts
                           if p.text and not p.thought)
            atoms = answer_atoms(
                text, self.ids, tool_question=self.tool_question
            )
            if atoms is not None:
                yield atoms

def verify(events):
    report = {}
    for inv, group in groupby(events, key=lambda e: e.invocation_id):
        label = Labeler()
        trace = [a for e in group for a in label(e)]
        report[inv] = {k: check(f, trace) for k, f in PROPS.items()}
    return report