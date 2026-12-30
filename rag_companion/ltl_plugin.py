import copy, json, logging

from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

from rag_companion.dfa_monitor import Monitor
from rag_companion.ltl_atoms import (
    SEARCH_TOOLS,
    answer_atoms,
    call_atoms,
    docs_of,
    ids_of,
    is_tool_question,
)
from rag_companion.rag_verify import PROPS

log = logging.getLogger("ltl")


# Properties judged over the whole session; `budget` is judged per turn.
SESSION_PROPS = {n: f for n, f in PROPS.items() if n != "budget"}
TURN_PROPS = {"budget": PROPS["budget"]}


class Run:
    """State for one ADK session, spanning all of its turns."""

    def __init__(self):
        self.monitor = Monitor(SESSION_PROPS)
        self.ids, self.calls = set(), set()
        self.turns: dict[str, Monitor] = {}
        self.tool_question_invocations: set[str] = set()

    def turn(self, invocation_id: str) -> Monitor:
        return self.turns.setdefault(invocation_id, Monitor(TURN_PROPS))


class LTLPlugin(BasePlugin):
    def __init__(self):
        super().__init__(name="ltl_monitor")
        self.runs: dict[str, Run] = {}

    def _run(self, ctx) -> Run:
        # Keyed by session so a follow-up turn keeps the evidence retrieved earlier.
        return self.runs.setdefault(ctx.session.id, Run())

    @staticmethod
    def _context_ids(ctx) -> str:
        session_id = getattr(getattr(ctx, "session", None), "id", "unknown")
        invocation_id = getattr(ctx, "invocation_id", "unknown")
        return f"session={session_id} invocation={invocation_id}"

    async def on_user_message_callback(
        self, *, invocation_context, user_message
    ):
        text = "".join(
            part.text
            for part in (user_message.parts or [])
            if part.text and not part.thought
        )
        if is_tool_question(text):
            run = self._run(invocation_context)
            run.tool_question_invocations.add(invocation_context.invocation_id)
        return None

    async def before_tool_callback(self, *, tool, tool_args, tool_context):
        if tool.name not in SEARCH_TOOLS:
            return None
        run = self._run(tool_context)
        key = (tool.name, json.dumps(tool_args, sort_keys=True))
        atoms = call_atoms(tool.name, repeated=key in run.calls)
        turn = run.turn(tool_context.invocation_id)
        bad = list(dict.fromkeys(
            run.monitor.would_violate(atoms)
            + turn.would_violate(atoms)
        ))
        if bad:
            log.warning(
                "blocked search tool=%s policy=%s %s",
                tool.name,
                bad,
                self._context_ids(tool_context),
            )
            return {"docs": [], "blocked_by_policy": bad}
        run.calls.add(key)
        turn.step(atoms)
        run.monitor.step(atoms)

    async def after_tool_callback(self, *, tool, tool_args, tool_context, result):
        blocked = isinstance(result, dict) and "blocked_by_policy" in result
        if tool.name not in SEARCH_TOOLS or blocked:
            return None
        run = self._run(tool_context)
        docs = docs_of(result)
        run.ids |= ids_of(docs)
        run.monitor.step({"hits"} if docs else {"empty"})
        log.info(
            "search result tool=%s hits=%d %s",
            tool.name,
            len(docs),
            self._context_ids(tool_context),
        )

    async def after_model_callback(self, *, callback_context, llm_response):
        parts = (llm_response.content and llm_response.content.parts) or []
        if llm_response.partial or any(p.function_call for p in parts):
            return None
        text = "".join(p.text for p in parts if p.text and not p.thought)
        run = self._run(callback_context)
        if not text.strip():
            thought_only = any(p.text and p.thought for p in parts)
            log.warning(
                "model returned no visible final content thought_only=%s %s",
                thought_only,
                self._context_ids(callback_context),
            )
            if run.calls:
                run.monitor.step({"abstain"})
                message = "NO_ANSWER"
            else:
                message = (
                    "I couldn't generate a response just now. Please try again."
                )
            return LlmResponse(content=types.Content(
                role="model", parts=[types.Part(text=message)]))

        invocation_id = callback_context.invocation_id
        tool_question = invocation_id in run.tool_question_invocations
        atoms = answer_atoms(text, run.ids, tool_question=tool_question)

        trial = copy.copy(run.monitor)          # try the step without committing
        bad = [n for n, v in trial.step(atoms).items() if not v.ok]
        if not bad:
            run.monitor = trial
            return None

        log.warning(
            "rejected final response policy=%s %s",
            bad,
            self._context_ids(callback_context),
        )
        run.monitor.step({"abstain"})
        return LlmResponse(content=types.Content(
            role="model", parts=[types.Part(text="NO_ANSWER")]))

    async def after_run_callback(self, *, invocation_context):
        run = self.runs.get(invocation_context.session.id)
        if run is None:
            return
        run.turns.pop(invocation_context.invocation_id, None)
        run.tool_question_invocations.discard(invocation_context.invocation_id)
        failed = [n for n, v in run.monitor.verdicts().items() if not v.ok]
        if failed:
            log.warning(
                "session ended with violations policy=%s %s",
                failed,
                self._context_ids(invocation_context),
            )