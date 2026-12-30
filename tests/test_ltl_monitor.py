import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.adk.events import Event
from google.genai import types

from rag_companion.dfa_monitor import check
from rag_companion.ltl_atoms import (
    CITATION_RE,
    answer_atoms,
    docs_of,
    ids_of,
    is_tool_question,
)
from rag_companion.ltl_plugin import LTLPlugin
from rag_companion.rag_verify import PROPS, Labeler, verify

BM25 = "search_opensearch_bm25"
HYBRID = "search_opensearch_hybrid"


def _call_event(name, args, inv="inv-1"):
    part = types.Part(function_call=types.FunctionCall(name=name, args=args, id="c"))
    return Event(author="rag_companion", invocation_id=inv,
                 content=types.Content(role="model", parts=[part]))


def _response_event(name, response, inv="inv-1"):
    part = types.Part(function_response=types.FunctionResponse(
        name=name, response=response, id="c"))
    return Event(author="rag_companion", invocation_id=inv,
                 content=types.Content(role="user", parts=[part]))


def _text_event(text, inv="inv-1"):
    return Event(author="rag_companion", invocation_id=inv,
                 content=types.Content(role="model", parts=[types.Part(text=text)]))


def _model_response(text):
    response = MagicMock(partial=False)
    response.content = types.Content(role="model", parts=[types.Part(text=text)])
    return response


def _empty_model_response(kind):
    response = MagicMock(partial=False)
    if kind == "none":
        response.content = None
    elif kind == "whitespace":
        response.content = types.Content(
            role="model", parts=[types.Part(text=" \n\t ")])
    else:
        response.content = types.Content(
            role="model",
            parts=[types.Part(text="private thought", thought=True)],
        )
    return response


@pytest.mark.unit
@pytest.mark.parametrize("text, expected", [
    ("see [ID: 9869602]", {"9869602"}),
    ("see [9869602]", {"9869602"}),
    ("see [ID:  abc-1.2]", {"abc-1.2"}),
    ("no citation here", set()),
])
def test_citation_regex_accepts_prompt_format(text, expected):
    assert set(CITATION_RE.findall(text)) == expected


@pytest.mark.unit
def test_docs_of_accepts_bare_list_and_wrapped_shapes():
    docs = [{"id": "1"}, {"id": 2}]
    assert docs_of(docs) == docs
    assert docs_of({"result": docs}) == docs
    assert docs_of({"docs": docs}) == docs
    assert docs_of(None) == []
    assert ids_of(docs) == {"1", "2"}


@pytest.mark.unit
def test_answer_atoms_flags_uncited_and_unknown_ids():
    assert answer_atoms("   ", {"1"}) is None
    assert answer_atoms("NO_ANSWER", {"1"}) == {"abstain"}
    assert answer_atoms("Fact [ID: 1].", {"1"}) == {"answer"}
    assert answer_atoms("Fact [ID: 9].", {"1"}) == {"answer", "bad_citation"}
    assert answer_atoms("Fact without citation.", {"1"}) == {"answer", "bad_citation"}


@pytest.mark.unit
def test_tool_questions_are_recognized_without_classifying_research_queries():
    assert is_tool_question("What search tools are available?")
    assert is_tool_question("List tools")
    assert is_tool_question("Show me your search tools")
    assert is_tool_question("How does BM25 compare with hybrid search?")
    assert is_tool_question("What does search_opensearch_knn do?")
    assert not is_tool_question("Use hybrid search to find recent BRCA1 studies.")
    assert not is_tool_question(
        "What are the effects of BRCA1 therapies found through hybrid search?"
    )
    assert answer_atoms("BM25 is lexical search.", set(), tool_question=True) == {
        "tool_info"
    }


@pytest.mark.unit
def test_fallback_property_requires_a_search_before_abstaining():
    no_search = [{"abstain"}]
    bm25_then_abstain = [{f"call_{BM25}", "call_search"}, {"empty"}, {"abstain"}]
    knn_then_abstain = [{"call_search_opensearch_knn", "call_search"}, {"empty"}, {"abstain"}]
    hybrid_then_abstain = [{f"call_{HYBRID}", "call_search"}, {"empty"}, {"abstain"}]
    assert check(PROPS["fallback"], no_search)[0] is False
    assert check(PROPS["fallback"], bm25_then_abstain)[0] is True
    assert check(PROPS["fallback"], knn_then_abstain)[0] is True
    assert check(PROPS["fallback"], hybrid_then_abstain)[0] is True


@pytest.mark.unit
def test_budget_and_repeat_properties():
    search = {"call_search"}
    four_searches = [search] * 4
    assert check(PROPS["budget"], four_searches[:3])[0] is True
    assert check(PROPS["budget"], four_searches)[0] is False

    repeat = [{"call_search", "repeated_call"}]
    assert check(PROPS["no_repeat"], repeat)[0] is False
    assert check(PROPS["no_repeat"], [search])[0] is True


@pytest.mark.unit
def test_labeler_builds_trace_from_events():
    events = [
        _call_event(BM25, {"query": "brca1", "limit": 5}),
        _response_event(BM25, {"result": [{"id": "7", "score": 1.0, "abstract": "x"}]}),
        _call_event(BM25, {"limit": 5, "query": "brca1"}),
        _text_event("Answer [ID: 7]."),
    ]
    label = Labeler()
    trace = [a for e in events for a in label(e)]
    assert trace == [
        {f"call_{BM25}", "call_search"},
        {"hits"},
        {f"call_{BM25}", "call_search", "repeated_call"},
        {"answer"},
    ]


@pytest.mark.unit
def test_verify_reports_each_invocation_separately():
    ok = [
        _call_event(BM25, {"query": "a"}, inv="ok"),
        _response_event(BM25, {"result": [{"id": "1"}]}, inv="ok"),
        _text_event("Done [ID: 1].", inv="ok"),
    ]
    bad = [_text_event("Unsupported claim.", inv="bad")]
    report = verify(ok + bad)
    assert report["ok"]["citations"] == (True, None)
    assert report["bad"]["citations"][0] is False


@pytest.mark.unit
def test_offline_verifier_allows_tool_explanation_without_citations():
    user = Event(
        author="user",
        invocation_id="tool-question",
        content=types.Content(
            role="user", parts=[types.Part(text="What search tools are available?")]
        ),
    )
    answer = _text_event(
        "BM25 is lexical search, k-NN is vector search, and hybrid combines them.",
        inv="tool-question",
    )
    report = verify([user, answer])["tool-question"]
    assert report["grounded"] == (True, None)
    assert report["citations"] == (True, None)
    assert report["terminates"] == (True, None)


def _tool(name):
    return SimpleNamespace(name=name)


def _ctx(inv="inv-1", session_id="sess-1"):
    return SimpleNamespace(invocation_id=inv, session=SimpleNamespace(id=session_id))


def _run(coro):
    return asyncio.run(coro)


@pytest.mark.unit
def test_plugin_blocks_fourth_search_and_returns_policy_result():
    plugin = LTLPlugin()
    args = {"query": "q"}
    for i in range(3):
        assert _run(plugin.before_tool_callback(
            tool=_tool(BM25), tool_args={"query": f"q{i}"}, tool_context=_ctx())) is None
    blocked = _run(plugin.before_tool_callback(
        tool=_tool(BM25), tool_args=args, tool_context=_ctx()))
    assert blocked == {"docs": [], "blocked_by_policy": ["budget"]}


@pytest.mark.unit
def test_plugin_blocks_repeated_search_with_policy_result():
    plugin = LTLPlugin()
    ctx = _ctx()
    args = {"query": "q", "limit": 5}
    assert _run(plugin.before_tool_callback(
        tool=_tool(BM25), tool_args=args, tool_context=ctx)) is None
    blocked = _run(plugin.before_tool_callback(
        tool=_tool(BM25), tool_args={"limit": 5, "query": "q"}, tool_context=ctx))
    assert blocked == {"docs": [], "blocked_by_policy": ["no_repeat"]}


@pytest.mark.unit
def test_plugin_rewrites_uncited_answer_to_no_answer():
    plugin = LTLPlugin()
    ctx = _ctx()
    _run(plugin.after_tool_callback(
        tool=_tool(BM25), tool_args={}, tool_context=ctx,
        result=[{"id": "1", "score": 1.0, "abstract": "x"}]))
    response = MagicMock(partial=False)
    response.content = types.Content(role="model", parts=[types.Part(text="Claim [ID: 99].")])
    response.content.parts[0].function_call = None
    out = _run(plugin.after_model_callback(callback_context=ctx, llm_response=response))
    assert out is not None
    assert out.content.parts[0].text == "NO_ANSWER"


@pytest.mark.unit
def test_plugin_keeps_cited_answer():
    plugin = LTLPlugin()
    ctx = _ctx()
    _run(plugin.after_tool_callback(
        tool=_tool(BM25), tool_args={}, tool_context=ctx,
        result=[{"id": "1", "score": 1.0, "abstract": "x"}]))
    response = MagicMock(partial=False)
    response.content = types.Content(role="model", parts=[types.Part(text="Claim [ID: 1].")])
    assert _run(plugin.after_model_callback(callback_context=ctx, llm_response=response)) is None


@pytest.mark.unit
def test_plugin_allows_tool_explanation_without_search_or_citations():
    plugin = LTLPlugin()
    ctx = _ctx()
    user_message = types.Content(
        role="user", parts=[types.Part(text="List tools")]
    )
    assert _run(plugin.on_user_message_callback(
        invocation_context=ctx, user_message=user_message)) is None

    response = _run(plugin.after_model_callback(
        callback_context=ctx,
        llm_response=_model_response(
            "The available tools are search_opensearch_bm25, "
            "search_opensearch_knn, and search_opensearch_hybrid."
        ),
    ))
    assert response is None
    assert plugin.runs["sess-1"].monitor.verdicts()["terminates"].ok


@pytest.mark.unit
def test_plugin_does_not_exempt_research_questions_that_mention_tools():
    plugin = LTLPlugin()
    ctx = _ctx()
    user_message = types.Content(
        role="user",
        parts=[types.Part(text="Use hybrid search to find recent BRCA1 studies.")],
    )
    _run(plugin.on_user_message_callback(
        invocation_context=ctx, user_message=user_message))

    response = _run(plugin.after_model_callback(
        callback_context=ctx,
        llm_response=_model_response("BRCA1 research has changed significantly."),
    ))
    assert response is not None
    assert response.content.parts[0].text == "NO_ANSWER"


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["none", "whitespace", "thought_only"])
def test_plugin_replaces_empty_response_without_search_with_retry_message(kind):
    plugin = LTLPlugin()
    ctx = _ctx()
    response = _run(plugin.after_model_callback(
        callback_context=ctx,
        llm_response=_empty_model_response(kind),
    ))
    assert response is not None
    assert response.content.parts[0].text == (
        "I couldn't generate a response just now. Please try again."
    )


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["none", "whitespace", "thought_only"])
def test_plugin_abstains_on_empty_response_after_search(kind):
    plugin = LTLPlugin()
    ctx = _ctx()
    assert _run(plugin.before_tool_callback(
        tool=_tool(BM25), tool_args={"query": "q"}, tool_context=ctx)) is None

    response = _run(plugin.after_model_callback(
        callback_context=ctx,
        llm_response=_empty_model_response(kind),
    ))
    assert response is not None
    assert response.content.parts[0].text == "NO_ANSWER"
    assert plugin.runs["sess-1"].monitor.verdicts()["fallback"].ok


@pytest.mark.unit
def test_plugin_accepts_follow_up_citing_earlier_turn_hits():
    plugin = LTLPlugin()
    session = SimpleNamespace(id="s")
    turn1 = SimpleNamespace(invocation_id="t1", session=session)
    turn2 = SimpleNamespace(invocation_id="t2", session=session)
    _run(plugin.after_tool_callback(
        tool=_tool(BM25), tool_args={}, tool_context=turn1,
        result=[{"id": "1", "score": 1.0, "abstract": "x"}]))
    _run(plugin.after_model_callback(
        callback_context=turn1,
        llm_response=_model_response("Claim [ID: 1].")))
    follow_up = _model_response("Explain: see [ID: 1].")
    assert _run(plugin.after_model_callback(
        callback_context=turn2, llm_response=follow_up)) is None


@pytest.mark.unit
def test_budget_resets_each_turn_within_a_session():
    plugin = LTLPlugin()
    session = SimpleNamespace(id="s")
    tool = _tool(BM25)
    for i in range(3):
        turn = SimpleNamespace(invocation_id="t1", session=session)
        assert _run(plugin.before_tool_callback(
            tool=tool, tool_args={"query": f"a{i}"}, tool_context=turn)) is None
    turn1_fourth = _run(plugin.before_tool_callback(
        tool=tool, tool_args={"query": "a3"},
        tool_context=SimpleNamespace(invocation_id="t1", session=session)))
    assert turn1_fourth == {"docs": [], "blocked_by_policy": ["budget"]}

    turn2 = SimpleNamespace(invocation_id="t2", session=session)
    assert _run(plugin.before_tool_callback(
        tool=tool, tool_args={"query": "b0"}, tool_context=turn2)) is None


@pytest.mark.unit
def test_turn_budget_state_is_discarded_after_the_turn():
    plugin = LTLPlugin()
    session = SimpleNamespace(id="s")
    turn = SimpleNamespace(invocation_id="t1", session=session)
    _run(plugin.before_tool_callback(
        tool=_tool(BM25), tool_args={"q": "a"}, tool_context=turn))
    _run(plugin.after_run_callback(invocation_context=turn))
    assert plugin.runs["s"].turns == {}
