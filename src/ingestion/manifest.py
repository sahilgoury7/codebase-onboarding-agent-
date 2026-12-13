"""Crash-safe JSON manifest (`data/index_meta.json`) for incremental git diff sync."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from src.config import get_settings


@dataclass(frozen=True)
class RepoManifestEntry:
    """Persisted indexing metadata for one repository after Chroma sync completes."""

    repo_id: str
    commit_sha: str
    embedding_model: str
    embedding_dim: int
    files_indexed: int
    total_chunks: int
    updated_at: str

    @classmethod
    def create(
        cls,
        repo_id: str,
        commit_sha: str,
        embedding_model: str,
        embedding_dim: int,
        files_indexed: int,
        total_chunks: int,
    ) -> "RepoManifestEntry":
        """Build a new manifest entry stamped with the current UTC ISO timestamp."""
        return cls(
            repo_id=repo_id,
            commit_sha=commit_sha,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
            files_indexed=files_indexed,
            total_chunks=total_chunks,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )

    @classmethod
    def from_dict(cls, repo_id: str, raw: dict[str, Any]) -> "RepoManifestEntry":
        """Reconstruct an entry from parsed JSON."""
        return cls(
            repo_id=repo_id,
            commit_sha=str(raw["commit_sha"]),
            embedding_model=str(raw["embedding_model"]),
            embedding_dim=int(raw.get("embedding_dim", 768)),
            files_indexed=int(raw.get("files_indexed", 0)),
            total_chunks=int(raw.get("total_chunks", 0)),
            updated_at=str(raw.get("updated_at", "")),
        )


class IndexManifestStore:
    """Manages `data/index_meta.json` using atomic writes to survive mid-run crashes."""

    def __init__(self, manifest_path: Path | None = None) -> None:
        self.manifest_path = manifest_path or get_settings().manifest_path

    def load_all(self) -> dict[str, RepoManifestEntry]:
        """Load all repository entries from disk (returns `{}` if manifest does not exist)."""
        if not self.manifest_path.is_file():
            return {}

        raw_text = self.manifest_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return {}

        data = json.loads(raw_text)
        if not isinstance(data, dict):
            raise ValueError(f"Corrupted manifest format in {self.manifest_path}: expected JSON object.")

        return {
            repo_id: RepoManifestEntry.from_dict(repo_id, entry_data)
            for repo_id, entry_data in data.items()
        }

    def get_repo(self, repo_id: str) -> RepoManifestEntry | None:
        """Fetch stored manifest entry for `repo_id`, or `None` if never indexed."""
        return self.load_all().get(repo_id)

    def _write_atomic(self, entries: dict[str, RepoManifestEntry]) -> None:
        """Write JSON to a temp file first and atomically swap via `os.replace`."""
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {repo_id: asdict(entry) for repo_id, entry in sorted(entries.items())}
        tmp_path = self.manifest_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, self.manifest_path)

    def upsert_repo(self, entry: RepoManifestEntry) -> None:
        """Save or update a repository entry only after ChromaDB sync has succeeded."""
        entries = self.load_all()
        entries[entry.repo_id] = entry
        self._write_atomic(entries)

    def remove_repo(self, repo_id: str) -> None:
        """Delete a repository's manifest record if present."""
        entries = self.load_all()
        if repo_id in entries:
            del entries[repo_id]
            self._write_atomic(entries)
