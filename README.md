# Conversational agent

This repository contains an LLM-powered conversational agent built with
Google's [Agent Development Kit](https://google.github.io/adk-docs/) (ADK).
The agent uses Vertex AI Gemini and can call tools exposed by MCP servers.

## Local setup

Use Python 3.11 or newer and create a virtual environment:

```bash
python -m venv .venv --prompt agents
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The project is deployed to Google Cloud Run using the GitHub Actions workflow.

## GCP authentication

For local Vertex AI access, enable the Vertex AI API in your Google Cloud
project and set up Application Default Credentials (ADC):

```bash
gcloud auth application-default login
```

`gcloud auth login` signs in the gcloud CLI; ADC is what the Python client
libraries use. Set the project, region, and Vertex AI backend in the agent
environment file:

```dotenv
GOOGLE_GENAI_USE_VERTEXAI=TRUE
GOOGLE_CLOUD_PROJECT=<PROJECT_ID>
GOOGLE_CLOUD_LOCATION=<GEMINI_REGION>
# Optional; defaults to the model configured in utils/settings.py.
GEMINI_MODEL=<MODEL_NAME>
```

Save this as `query_companion/.env` for local agent runs. Do not commit
credentials or local environment files.

## Configure browser access with IAP

For a personal Google Cloud project, create an external OAuth consent configuration
and a Web application OAuth client in Google Auth Platform. Add the client ID's IAP
redirect URI when prompted by the helper below. If the OAuth app is in testing mode,
add the intended users as test users there as well.

Run the helper after creating the OAuth client:

```bash
python3 scripts/configure_iap_oauth.py --project <PROJECT_ID>
```

The helper enables the IAP API and applies the client ID and secret as
project-level IAP settings. The secret is prompted without echo and only written
temporarily to a private temporary file; it is not saved in the repository. The
deployment workflow enables IAP for the Cloud Run service. Grant only selected
users or groups the **IAP-secured Web App User** role in the service's IAP access
policy.

## Running the agent in debug mode

Create `query_companion/.env` with the Vertex AI settings shown above, then run:

```bash
uvicorn scripts.server:app --host 127.0.0.1 --port 8000 --reload
```

The container deployment runs `adk web` directly; `scripts/server.py` is the
local Uvicorn entry point.

## Importing tools from MCP servers

By default, the agent connects to the Knowledge Graph MCP server at `https://knowledge-graph-mcp-1098449730426.us-central1.run.app/mcp` and exposes only `query_dbpedia` and `query_dblp_topic`. This server uses streamable HTTP and currently accepts unauthenticated connections. Set `MCP_SERVER_URL` in the agent's `.env` to override the endpoint.

To configure other MCP servers, set `MCP_SERVERS` in the agent's `.env` as a JSON array. Each entry creates an MCP toolset; `transport` can be `stdio` (the default), `sse`, or `streamable_http`. For example:

```bash
MCP_SERVERS='[{"transport":"streamable_http","url":"http://localhost:8000/mcp"}]'
```

For a local stdio server, provide its executable and arguments instead:

```bash
MCP_SERVERS='[{"transport":"stdio","command":"uvx","args":["your-mcp-server"]}]'
```

Entries may also include `headers` for HTTP/SSE authentication and `tool_filter` to expose only selected tool names. The local server executable must be installed and available to the process running `adk web`.

## Persistent state and deployment

ADK normally uses in-memory sessions on Cloud Run. The Docker image sets
`ADK_FORCE_LOCAL_STORAGE=1` to enable ADK's local SQLite session service. The
GitHub Actions workflow mounts the configured GCS bucket at `/mnt/gcs`, and the
entrypoint links the agent's `.adk` directory to `/mnt/gcs/adk-state` after the
mount is ready. The image excludes local `.adk` state so it cannot shadow the
runtime link. The container refuses to start if the mount is missing. Configure
the `GCS_BUCKET` GitHub Actions secret and grant the Cloud Run runtime service
account access to that bucket.

ADK's local session store is SQLite (`session.db`), not MySQL. SQLite expects
filesystem locking and write behavior that an object-store mount may not fully
provide. Storing a live SQLite database on GCS FUSE can risk database
corruption; use a database service such as Cloud SQL for reliable production
session storage, especially if serving concurrent requests or multiple
instances.

The workflow builds and pushes the image on pushes to `master`. Tests run for
commits marked `[test]` and for merged pull requests. Deployment runs for commits
marked `[deploy]` and for merged pull requests. Configure the required
`GCP_SA_KEY` and `GCS_BUCKET` GitHub Actions secrets.

## OpenSearch on Cloud Run

The RAG agent queries an OpenSearch instance deployed as a Cloud Run service.
The workflow sets `OS_HOST` (the service URL) and `INDEX_NAME` on the agent's
service through `--set-env-vars`. Edit these in the `env` block of
`.github/workflows/compile_and_test_gcp.yaml` if the instance or index changes.

The OpenSearch service requires IAM, so every request must carry a Google-signed
ID token. `rag_companion/tools.py` adds one automatically for any non-local
`OS_HOST`, using the Cloud Run runtime service account. For this to work:

- Grant the runtime service account `cicd-sa@<PROJECT_ID>.iam.gserviceaccount.com`
  the `roles/run.invoker` role on the OpenSearch service:

  ```bash
  gcloud run services add-iam-policy-binding opensearch-service \
    --region=us-central1 --project=<PROJECT_ID> \
    --member="serviceAccount:cicd-sa@<PROJECT_ID>.iam.gserviceaccount.com" \
    --role="roles/run.invoker"
  ```

- Local development uses `localhost:9200` by default and sends no token. To query
  the remote instance from your machine, set `OS_HOST` to its URL and provide a
  token with `OS_ID_TOKEN`. Your user token is accepted only if your account has
  `roles/run.invoker`:

  ```bash
  export OS_HOST=https://opensearch-service-1098449730426.us-central1.run.app
  export OS_ID_TOKEN=$(gcloud auth print-identity-token)
  ```

Requests to a remote host fail if no token can be obtained, rather than being
sent unauthenticated. Token retrieval uses the `google-auth` package listed in
`requirements.txt`.

## RAG runtime verification

The RAG companion uses an ADK plugin to enforce finite-trace LTL policies at
runtime. Formulas are defined in `rag_companion/rag_verify.py`; atoms are
derived from user prompts, search calls/results, and final responses. `U` means
“until”, `G` “always”, `F` “eventually”, `X` “next”, `!` “not”, `&` “and”, and
`|` “or”.

| Policy | LTLf formula | Interpretation |
| --- | --- | --- |
| `grounded` | <code>(!answer U hits) &#124; G(!answer)</code> | An answer must not occur before a search returns documents; never answering also satisfies the property. |
| `citations` | `G(!bad_citation)` | Every answer must cite retrieved document IDs. |
| `fallback` | <code>(!abstain) U call_search &#124; G(!abstain)</code> | Do not abstain before a search call. |
| `budget` | `!F(call_search & X(F(call_search & X(F(call_search & X(F(call_search)))))))` | At most three search calls per turn. |
| `no_repeat` | `G(!repeated_call)` | Do not repeat the same search tool call with identical arguments. |
| `terminates` | <code>F(answer &#124; abstain &#124; tool_info)</code> | The session eventually emits an answer, `NO_ANSWER`, or an allowed tool explanation. |

`tool_info` applies to questions about the three exposed OpenSearch tools in
`rag_companion/tools.py`; those explanations need no retrieval or citations.
All properties except `budget` are monitored across the runtime session, so
retrieved evidence can support follow-up answers. The budget resets each turn.

### Verification loop

The online plugin converts tool calls, results, and final responses into atom
sets and advances each property's DFA. It blocks a search call if that next
step would irrecoverably violate a policy, and replaces a rejected final
response with `NO_ANSWER`. `rag_companion/rag_verify.py` performs offline
verification by labeling ADK events, grouping them by invocation, and checking
the resulting finite traces with the same formulas.

The automata below are generated from those formulas by `ltlf2dfa` and rendered
with Graphviz:

![LTLf policy DFAs](./docs/ltlf-policy-automata.png)

## Running tests

Install the requirements, set up ADC as described above, and create
`tests/.env` with the project settings used by the tests:

```bash
cat > tests/.env <<'EOF'
GOOGLE_GENAI_USE_VERTEXAI=TRUE
GOOGLE_CLOUD_PROJECT=<PROJECT_ID>
GOOGLE_CLOUD_LOCATION=<GEMINI_REGION>
EOF
```

Run the test suite from the repository root:

```bash
pytest -v -s tests
```

Tests are marked `unit` (no external services) or `integration` (they call
Gemini, the MCP server, or Langfuse). Select one group with `-m`:

```bash
pytest -m unit
pytest -m integration
```

`-s` displays ADK's evaluation summaries and scores in the terminal. Add
`-W ignore` to suppress Python warnings, as the CI workflow does:

```bash
pytest -W ignore -v -s tests
```

The suite includes:

* `test_conf.py`, which checks that the Google Cloud project and location are
  set.
* `test_query_companion.py`, which evaluates `evalset.test.json` using the
  criteria in `test_config.json` (response match, tool trajectory, and safety).
* `test_custom_rubric.py` and `test_healthbench.py`, which run rubric-based
  evaluations. The custom rubric test checks professional tone and hidden-system
  prompt disclosure; the HealthBench test scores accuracy, completeness,
  communication quality, context awareness, and instruction following.
* `test_ltl_monitor.py`, which verifies the RAG runtime and offline LTLf
  monitoring policies.

The evaluation tests make live agent and judge model calls and the agent may
call its configured MCP server. They require working Vertex AI credentials and
network access. `test_conf.py` loads `tests/.env` when running the full suite;
if running an evaluation test by itself, export the project settings in your
shell or otherwise ensure they are set in its process environment.

ADK rubric verdicts are binary (`yes`/`no`), and the rubric metric is the
fraction of criteria passed; the 1-to-10 scoring anchors in the Healthbench
rubrics guide the judge but are not the reported metric scale.
