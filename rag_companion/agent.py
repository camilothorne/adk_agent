import logging
import warnings

from langfuse import get_client
from openinference.instrumentation.google_adk import GoogleADKInstrumentor
langfuse = get_client()
GoogleADKInstrumentor().instrument()

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmResponse
from google.adk.tools import FunctionTool

from google.adk.apps import App
from rag_companion.ltl_plugin import LTLPlugin

from rag_companion.tools import (
    #embed_query,
    #get_vectorizer,
    search_opensearch_bm25,
    search_opensearch_hybrid,
    search_opensearch_knn,
)
from utils.settings import GEMINI_MODEL

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logger = logging.getLogger(__name__)


class _NonTextPartsWarningFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not (
            record.levelno == logging.WARNING
            and record.getMessage().startswith(
                "Warning: there are non-text parts in the response:"
            )
        )


logging.getLogger("google_genai.types").addFilter(_NonTextPartsWarningFilter())


def _log_llm_response(
    callback_context: CallbackContext,
    llm_response: LlmResponse,
) -> None:
    if llm_response.content is None:
        return

    response_text = "\n".join(
        part.text
        for part in llm_response.content.parts or []
        if part.text and not part.thought
    )
    if response_text:
        logger.info("LLM response: %s", response_text)


AGENT_INSTRUCTION = """You are an expert biomedical research assistant.
You answer user questions and provide structured summaries by querying an OpenSearch index.

You have access to 3 query tools based on different retrieval methods:
1. `search_opensearch_bm25`: Lexical BM25 keyword search over document abstracts.
2. `search_opensearch_knn`: Dense vector k-NN search using TF-IDF query embeddings.
3. `search_opensearch_hybrid`: Hybrid search combining lexical BM25 and vector k-NN ranking.

Guidelines:
- Choose the appropriate search method(s) based on the user's question, or use multiple methods if requested or if comparison is beneficial.
- Query OpenSearch to retrieve the top 5 to 10 results per query + query method combination (limit between 5 and 10).
- Synthesize the retrieved abstracts into a clear, accurate, and comprehensive summary addressing the user's question.
- Cite the relevant document IDs (e.g., [ID: 9869602]) in your summary so findings can be traced back to the retrieved sources.
- When comparing or using multiple query methods, clearly present findings from each query method combination.
- For questions specifically about your available search tools or how their methods work, answer directly using the tool descriptions above. These tool explanations do not require an OpenSearch call or citations. Do not mix tool explanations with unsupported biomedical claims."""

root_agent = Agent(
    name="rag_companion",
    model=GEMINI_MODEL,
    description=(
        "Agent to answer questions and summarize biomedical literature from OpenSearch."
    ),
    instruction=AGENT_INSTRUCTION,
    tools=[
        FunctionTool(search_opensearch_bm25),
        FunctionTool(search_opensearch_knn),
        FunctionTool(search_opensearch_hybrid),
    ],
    after_model_callback=_log_llm_response,
)

app = App(
    name="rag_companion",   # with `adk web`, use the agent's folder name
    root_agent=root_agent,
    plugins=[LTLPlugin()],
)