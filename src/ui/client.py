"""Thin HTTP client and citation parser used by the Streamlit UI."""

import os
import re
from typing import Any

import httpx

CITATION_LABEL_RE = re.compile(r"^\[([A-Za-z0-9_./\\-]+):[Ll]?(\d+)(?:-[Ll]?(\d+))?\]$")


def get_api_base_url() -> str:
    """Resolve FastAPI backend base URL from env or Streamlit secrets."""
    env_url = os.getenv("API_BASE_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")

    try:
        import streamlit as st

        secret_url = str(st.secrets.get("API_BASE_URL", "")).strip()
        if secret_url:
            return secret_url.rstrip("/")
    except Exception:
        pass

    return "http://127.0.0.1:8000"


def parse_citation_label(label: str) -> tuple[str, int, int] | None:
    """Parse `[file_path:Lstart-Lend]` or `[file_path:Lline]` into `(path, start, end)`."""
    match = CITATION_LABEL_RE.match(label.strip())
    if not match:
        return None
    path = match.group(1).replace("\\", "/")
    start = int(match.group(2))
    end = int(match.group(3)) if match.group(3) else start
    return path, start, end


def _raise_for_api_error(response: httpx.Response) -> None:
    """Extract clean `detail` message from FastAPI JSON errors."""
    if response.is_success:
        return
    try:
        detail = response.json().get("detail", response.text)
    except Exception:
        detail = response.text or f"HTTP {response.status_code}"
    raise RuntimeError(f"API error ({response.status_code}): {detail}")


class OnboardingApiClient:
    """Synchronous HTTP client keeping Streamlit completely decoupled from backend storage."""

    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = (base_url or get_api_base_url()).rstrip("/")

    def health(self, timeout: float = 65.0) -> dict[str, Any]:
        # Allow enough time for free-tier cloud hosts (e.g. Render) to complete cold starts.
        resp = httpx.get(f"{self.base_url}/health", timeout=timeout)
        _raise_for_api_error(resp)
        return resp.json()

    def list_repos(self, timeout: float = 30.0) -> list[dict[str, Any]]:
        resp = httpx.get(f"{self.base_url}/repos", timeout=timeout)
        _raise_for_api_error(resp)
        return resp.json().get("repos", [])

    def get_tree(self, repo_url: str, timeout: float = 30.0) -> str:
        resp = httpx.get(
            f"{self.base_url}/repos/tree",
            params={"repo_url": repo_url},
            timeout=timeout,
        )
        _raise_for_api_error(resp)
        return str(resp.json().get("file_tree", ""))

    def get_snippet(
        self,
        repo_url: str,
        file_path: str,
        start_line: int,
        end_line: int,
    ) -> str:
        resp = httpx.get(
            f"{self.base_url}/repos/snippet",
            params={
                "repo_url": repo_url,
                "file_path": file_path,
                "start_line": start_line,
                "end_line": end_line,
            },
            timeout=10.0,
        )
        _raise_for_api_error(resp)
        return str(resp.json().get("snippet", ""))

    def index_repo(
        self,
        repo_url: str,
        force_reindex: bool = False,
        sync: bool = True,
    ) -> dict[str, Any]:
        # First-time Gemini Free Tier indexing can take several minutes on 40-100 file repos.
        resp = httpx.post(
            f"{self.base_url}/repos/index",
            json={
                "repo_url": repo_url,
                "force_reindex": force_reindex,
                "sync": sync,
            },
            timeout=600.0,
        )
        _raise_for_api_error(resp)
        return resp.json()

    def query(
        self,
        repo_url: str,
        question: str,
        session_id: str = "streamlit",
    ) -> dict[str, Any]:
        resp = httpx.post(
            f"{self.base_url}/query",
            json={
                "repo_url": repo_url,
                "question": question,
                "session_id": session_id,
            },
            timeout=120.0,
        )
        _raise_for_api_error(resp)
        return resp.json()

    def submit_feedback(
        self,
        run_id: str,
        score: float,
        comment: str | None = None,
        key: str = "user_feedback",
    ) -> dict[str, Any]:
        """Log user feedback (thumbs up/down) onto a traced LangSmith run."""
        resp = httpx.post(
            f"{self.base_url}/feedback",
            json={
                "run_id": run_id,
                "score": score,
                "comment": comment,
                "key": key,
            },
            timeout=15.0,
        )
        _raise_for_api_error(resp)
        return resp.json()
