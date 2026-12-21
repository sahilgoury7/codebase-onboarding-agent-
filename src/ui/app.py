"""Streamlit UI for indexing GitHub repositories and chatting with verified citations."""

from pathlib import Path
import sys
import uuid

# `streamlit run src/ui/app.py` puts `src/ui/` on sys.path instead of the repo root.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st

from src.ui.client import OnboardingApiClient, parse_citation_label

st.set_page_config(
    page_title="Codebase Onboarding Agent",
    page_icon="🧭",
    layout="wide",
)


def _init_session_state() -> None:
    """Initialize Streamlit session keys for active repo, chat history, and session_id."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]
    if "active_repo_url" not in st.session_state:
        st.session_state.active_repo_url = ""
    if "index_summary" not in st.session_state:
        st.session_state.index_summary = None
    if "file_tree" not in st.session_state:
        st.session_state.file_tree = ""
    if "messages" not in st.session_state:
        st.session_state.messages = []


def _render_sidebar(client: OnboardingApiClient) -> bool:
    """Render backend health, repo selector, indexing controls, and file tree."""
    backend_online = False
    with st.sidebar:
        st.header("Repository Setup")

        with st.spinner(f"Connecting to backend ({client.base_url})... Cold start may take up to 60s."):
            try:
                health = client.health()
                backend_online = True
                st.success(
                    f"API Online | LLM: `{health['groq_model']}` "
                    f"(Fallback: `{health['gemini_fallback_model']}`)"
                )
            except Exception as exc:
                st.error(f"Backend unreachable at `{client.base_url}`: {exc}")
                if "127.0.0.1" in client.base_url or "localhost" in client.base_url:
                    st.caption(
                        "Local mode: run `uvicorn src.api.main:app --reload` in another terminal, "
                        "or set `API_BASE_URL` in Streamlit Secrets for a deployed backend."
                    )
                else:
                    st.caption("If using Render free tier, the server may still be waking up.")
                if st.button("Retry / Wake Up Backend", use_container_width=True):
                    st.rerun()

        # Quick switcher for already-indexed repositories
        indexed_repos: list[dict] = []
        if backend_online:
            try:
                indexed_repos = client.list_repos()
            except Exception as exc:
                st.warning(f"Could not fetch indexed repos: {exc}")

        if indexed_repos:
            repo_options = [item["repo_id"] for item in indexed_repos]
            selected = st.selectbox(
                "Previously Indexed Repositories",
                options=["(Enter new URL below)", *repo_options],
            )
            if selected != "(Enter new URL below)":
                selected_url = f"https://github.com/{selected}"
                if selected_url != st.session_state.active_repo_url:
                    st.session_state.active_repo_url = selected_url
                    st.session_state.messages = []
                    match = next(r for r in indexed_repos if r["repo_id"] == selected)
                    st.session_state.index_summary = {
                        "repo_id": match["repo_id"],
                        "mode": "existing",
                        "commit_sha": match["commit_sha"],
                        "files_indexed": match["files_indexed"],
                        "total_chunks": match["total_chunks"],
                        "sync_time_sec": 0.0,
                    }
                    try:
                        st.session_state.file_tree = client.get_tree(selected_url)
                    except Exception:
                        st.session_state.file_tree = ""

        repo_url = st.text_input(
            "Public GitHub URL",
            value=st.session_state.active_repo_url,
            placeholder="https://github.com/pallets/itsdangerous",
        )
        col1, col2 = st.columns(2)
        sync_clicked = col1.button("Index / Sync", type="primary", use_container_width=True)
        force_reindex = col2.checkbox("Force Full", value=False)

        if sync_clicked:
            if not repo_url.strip():
                st.warning("Please type or paste a public GitHub URL above first.")
            else:
                with st.spinner("Cloning / syncing repository & generating embeddings..."):
                    try:
                        summary = client.index_repo(
                            repo_url=repo_url.strip(),
                            force_reindex=force_reindex,
                            sync=not force_reindex,
                        )
                        st.session_state.active_repo_url = repo_url.strip()
                        st.session_state.index_summary = summary
                        st.session_state.file_tree = summary.get("file_tree", "")
                        st.session_state.messages = []
                        st.success(f"Synced `{summary['repo_id']}` ({summary['mode']})")
                    except Exception as exc:
                        st.error(str(exc))

        if st.session_state.index_summary:
            summary = st.session_state.index_summary
            st.divider()
            st.subheader("Indexing Summary")
            m1, m2 = st.columns(2)
            m1.metric("Files Indexed", summary.get("files_indexed", 0))
            m2.metric("Total Chunks", summary.get("total_chunks", 0))
            st.caption(
                f"Mode: `{summary.get('mode', '-')}` | "
                f"Commit: `{str(summary.get('commit_sha', ''))[:7]}` | "
                f"Time: `{summary.get('sync_time_sec', 0)}s`"
            )

        if st.session_state.file_tree:
            with st.expander("Repository File Tree", expanded=False):
                st.code(st.session_state.file_tree, language="text")

        st.divider()
        if st.button("New Chat Session", use_container_width=True):
            st.session_state.session_id = str(uuid.uuid4())[:8]
            st.session_state.messages = []
            st.rerun()

    return backend_online


def _render_assistant_extras(
    client: OnboardingApiClient,
    msg: dict,
    msg_idx: int = 0,
) -> None:
    """Render verification badge, expandable code snippets, metrics, and LangSmith feedback."""
    verified = msg.get("verified", True)
    citations = msg.get("citations", [])
    unverified = msg.get("unverified_claims", [])

    if verified:
        st.caption(
            f"Verified | Steps: `{msg.get('steps', 0)}` | "
            f"Verify retries: `{msg.get('verify_attempts', 0)}` | "
            f"Latency: `{msg.get('latency_sec', 0)}s`"
        )
    else:
        st.warning("Unverified claims detected:\n- " + "\n- ".join(unverified))

    run_id = msg.get("run_id")
    if run_id:
        recorded = msg.get("feedback")
        if recorded == "up":
            st.caption("Feedback saved to LangSmith: 👍 Helpful")
        elif recorded == "down":
            st.caption("Feedback saved to LangSmith: 👎 Needs work")
        else:
            fcol1, fcol2, _ = st.columns([1, 1, 6])
            if fcol1.button("👍", key=f"fb_up_{msg_idx}", help="Mark answer helpful"):
                try:
                    client.submit_feedback(run_id=str(run_id), score=1.0)
                    msg["feedback"] = "up"
                    st.rerun()
                except Exception as exc:
                    st.caption(f"Feedback skipped: {exc}")
            if fcol2.button("👎", key=f"fb_down_{msg_idx}", help="Flag answer as unhelpful"):
                try:
                    client.submit_feedback(run_id=str(run_id), score=0.0)
                    msg["feedback"] = "down"
                    st.rerun()
                except Exception as exc:
                    st.caption(f"Feedback skipped: {exc}")

    if citations:
        with st.expander(f"Verified Code Citations ({len(citations)})", expanded=False):
            for label in citations:
                st.markdown(f"**{label}**")
                parsed = parse_citation_label(label)
                if parsed and st.session_state.active_repo_url:
                    path, start_line, end_line = parsed
                    try:
                        snippet = client.get_snippet(
                            repo_url=st.session_state.active_repo_url,
                            file_path=path,
                            start_line=start_line,
                            end_line=end_line,
                        )
                        st.code(snippet, language="python")
                    except Exception as exc:
                        st.caption(f"Could not load snippet: {exc}")


def main() -> None:
    """Run the Streamlit Codebase Onboarding Agent interface."""
    _init_session_state()
    client = OnboardingApiClient()

    st.title("Codebase Onboarding Agent")
    st.caption("Ask architecture, setup, or symbol questions grounded with verified line citations.")

    backend_online = _render_sidebar(client)

    if not st.session_state.active_repo_url:
        if backend_online:
            st.info("Select an indexed repository or enter a public GitHub URL in the sidebar to begin.")
        else:
            st.warning(
                "Waiting for the FastAPI backend to come online. "
                "Check the sidebar status, click **Retry / Wake Up Backend**, or paste a GitHub URL and click **Index / Sync** once connected."
            )
        return

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_assistant_extras(client, msg, msg_idx=idx)

    prompt = st.chat_input("Ask a question about this codebase...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Investigating codebase with LangGraph tools..."):
                try:
                    resp = client.query(
                        repo_url=st.session_state.active_repo_url,
                        question=prompt,
                        session_id=st.session_state.session_id,
                    )
                    assistant_msg = {
                        "role": "assistant",
                        "content": resp["answer"],
                        "citations": resp.get("citations", []),
                        "unverified_claims": resp.get("unverified_claims", []),
                        "verified": resp.get("verified", True),
                        "steps": resp.get("steps", 0),
                        "verify_attempts": resp.get("verify_attempts", 0),
                        "latency_sec": resp.get("latency_sec", 0.0),
                        "run_id": resp.get("run_id"),
                        "feedback": None,
                    }
                    st.markdown(assistant_msg["content"])
                    st.session_state.messages.append(assistant_msg)
                    _render_assistant_extras(
                        client,
                        assistant_msg,
                        msg_idx=len(st.session_state.messages) - 1,
                    )
                except Exception as exc:
                    st.error(str(exc))


if __name__ == "__main__":
    main()
