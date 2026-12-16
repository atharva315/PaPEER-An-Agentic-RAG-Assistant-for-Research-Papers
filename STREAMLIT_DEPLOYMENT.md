# Streamlit Community Cloud deployment

This is the supported deployment path for the current single-operator PaPEER demo. The application is hosted by Streamlit Community Cloud; Gemini, Tavily and Qdrant remain managed external services.

## Deployment configuration

| Setting | Value |
|---|---|
| Repository | `atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers` |
| Branch | `main` after the deployment PR is merged |
| Entrypoint | `app.py` |
| Python | `3.12` (pinned by `.python-version`) |
| App visibility | `Only specific people can view this app` |

For the initial acceptance test, the app may be connected to `feature/streamlit-community-cloud`. After that branch is merged, change the app's connected branch to `main`. Streamlit Community Cloud will update the deployment from the selected GitHub branch.

## Repository deployment files

- `pyproject.toml` declares the Python runtime dependencies, including PDF, Markdown and HTML ingestion.
- `uv.lock` locks the resolved environment. Community Cloud detects `uv.lock` and uses uv for dependency installation.
- `packages.txt` installs `libmagic1`, the Linux system library used by Unstructured.
- `.python-version` selects Python 3.12.

Keep `uv.lock` synchronized with `pyproject.toml`. When changing runtime dependencies, regenerate the lockfile with `uv lock`, verify it with `uv lock --check`, and test with `uv sync --locked`.

## Create or reconnect the app

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with the GitHub account that can access the repository.
2. Create an app (or open the existing PaPEER app settings).
3. Select the repository above, the branch being deployed, and `app.py` as the entrypoint.
4. In Advanced settings, select Python 3.12 and configure the secrets below.
5. Save and deploy. Check **Manage app → Cloud logs** if startup or dependency installation fails.

## Required secrets

Enter these in the Streamlit app's Secrets settings. Replace the placeholders with the values from the private local environment. Do not commit real keys, a `.env` file or `.streamlit/secrets.toml` to GitHub.

```toml
GOOGLE_API_KEY = "YOUR_GEMINI_API_KEY"
GOOGLE_GENAI_USE_VERTEXAI = "false"

GEMINI_CHAT_MODEL = "gemini-3.5-flash-lite"
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
GEMINI_EMBEDDING_DIM = "3072"
GEMINI_MAX_RETRIES = "1"
GEMINI_TIMEOUT = "60"

TAVILY_API_KEY = "YOUR_TAVILY_API_KEY"

QDRANT_URL = "YOUR_QDRANT_URL"
QDRANT_API_KEY = "YOUR_QDRANT_API_KEY"

GEMINI_VISION_MODEL = "gemini-3.5-flash-lite"
PAPEER_ENABLE_VISION = "false"
PAPEER_PDF_DPI = "240"

PAPEER_INDEX_BATCH_SIZE = "16"
PAPEER_INDEX_MAX_ATTEMPTS = "4"
PAPEER_INDEX_RETRY_BASE_SECONDS = "2"
PAPEER_INDEX_RETRY_MAX_SECONDS = "60"
```

Root-level secret keys are read by the application's environment-variable configuration. Keep secrets in Streamlit settings, not in source code or commits.

## Privacy and intended use

The GitHub repository is public, but the deployed app must be restricted separately in Streamlit:

1. Open the app's **Settings → Sharing**.
2. Set **Who can view this app** to **Only specific people can view this app**.
3. Do not invite viewers for the single-operator demo.

PaPEER itself does not implement in-app login or per-user authorization. Everyone admitted to the Streamlit app uses the same application session workspace. Do not switch the app to public visibility or treat this hosting setup as a multi-user deployment.

## Data persistence limitations

The application stores some state on the local filesystem:

| Local path | Purpose |
|---|---|
| `sessions.json` | Session list and metadata |
| `checkpoints.db` | LangGraph conversation checkpoints |
| `ingestion_jobs.sqlite3` | Resumable indexing job ledger |
| `embedding_cache/` | Cached embeddings |
| `document_assets/` | Extracted PDF images and graphics |
| `visual_cache/` | Cached visual descriptions |

Streamlit Community Cloud does not guarantee persistence of application-local files across restarts or redeployments. A browser refresh or opening the app on another device does not necessarily restart the server, so those actions may continue to show the same session. Do not interpret that as durable storage.

Qdrant Cloud separately stores indexed chunks, vectors and payloads. However, PaPEER associates each Qdrant collection with a local session UUID. If local session metadata and checkpoints are lost, an existing Qdrant collection may remain but may no longer be discoverable from the app's session list.

For this single-operator demo:
- Use a small, non-sensitive demonstration paper.
- Keep the current running app available during a live demonstration.
- If a restart or redeployment loses the local session, create a new chat and upload/index the paper again.
- Do not rely on Streamlit Community Cloud local files as a backup.

## Live acceptance checklist

After each first deployment or change of the deployed branch, verify:

- App starts and opens without import or configuration errors.
- The document upload control is available.
- A selectable-text PDF uploads and indexing reaches `COMPLETED`.
- Document questions return grounded answers with source citations and a source map.
- Direct answers, Tavily web retrieval and claim verification work.
- Latest Graph State renders and shows the expected route and evidence.
- BTW, session switching and progressive answer output work.
- The app remains private in Streamlit Sharing settings.

The free Community Cloud service can hibernate an app after 12 hours without traffic and has shared resource limits. Open the app before a planned interview or recording; a sleeping app needs to wake before it can be used.

## Updating the deployment after merging the feature branch

Streamlit identifies an app by its GitHub owner, repository, branch and entrypoint. Its documented procedure for changing those GitHub coordinates is to delete the existing Community Cloud app and redeploy it with the new coordinates. Therefore, moving the tested deployment from `feature/streamlit-community-cloud` to `main` requires a delete-and-redeploy step; do not expect an in-place branch edit.

1. Before deleting the current app, record its custom subdomain and confirm that the runtime secrets are available in your private local environment. Never paste them into GitHub or chat.
2. In the Streamlit Community Cloud workspace, delete only the PaPEER app. Do not delete the GitHub repository or the Qdrant Cloud cluster.
3. Create the app again using this repository, branch `main`, and entrypoint `app.py`.
4. Set Python to 3.12, re-enter the same secrets in Advanced settings, and use the previous custom subdomain if it is available.
5. Deploy, then set **Settings → Sharing → Only specific people can view this app** again. Verify the app is private.
6. Run the live acceptance checklist above against the main-branch deployment.

Redeployment starts a fresh application runtime. Local session metadata, LangGraph checkpoints, the ingestion ledger and local caches/assets should be treated as reset. Qdrant Cloud data is external and is not deleted by deleting the Streamlit app, but its old per-session collections may no longer be linked to the new local session list. Start a new chat and upload/index the demonstration paper again after redeployment.

Keep the Streamlit secrets private. GitHub is the source of application code; Streamlit settings hold runtime credentials.

## Official references

- [Deploy an app on Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [Community Cloud app dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
- [Secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)
- [Share an app and change its visibility](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)
- [Manage an app, logs and resource limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)
