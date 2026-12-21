"""Pydantic request and response schemas for the FastAPI onboarding service."""

from pydantic import BaseModel, Field, field_validator


class IndexRequest(BaseModel):
    """Payload for `POST /repos/index`."""

    repo_url: str = Field(
        ...,
        description="Public HTTPS GitHub URL (e.g. https://github.com/pallets/itsdangerous).",
    )
    force_reindex: bool = Field(
        default=False,
        description="Force full re-index even if the repository commit SHA is unchanged.",
    )
    sync: bool = Field(
        default=True,
        description="Use incremental git diff sync when repository was previously indexed.",
    )

    @field_validator("repo_url")
    @classmethod
    def validate_non_empty_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("repo_url cannot be empty.")
        return cleaned


class IndexResponse(BaseModel):
    """Response returned after full or incremental repository indexing."""

    repo_id: str
    mode: str
    commit_sha: str
    files_indexed: int
    files_added: int
    files_modified: int
    files_deleted: int
    total_chunks: int
    sync_time_sec: float
    file_tree: str = ""


class RepoInfo(BaseModel):
    """Metadata summary for one indexed repository."""

    repo_id: str
    commit_sha: str
    embedding_model: str
    files_indexed: int
    total_chunks: int
    updated_at: str


class ReposListResponse(BaseModel):
    """Response returned by `GET /repos`."""

    repos: list[RepoInfo]


class QueryRequest(BaseModel):
    """Payload for `POST /query`."""

    repo_url: str = Field(..., description="Public HTTPS GitHub URL of an indexed repository.")
    question: str = Field(..., description="Developer question about the repository.")
    session_id: str = Field(
        default="default",
        description="Conversation thread identifier scoped per repository.",
    )

    @field_validator("repo_url", "question", "session_id")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned


class QueryResponse(BaseModel):
    """Grounded onboarding answer with verified citations and execution metrics."""

    repo_id: str
    answer: str
    citations: list[str]
    unverified_claims: list[str]
    verified: bool
    steps: int
    verify_attempts: int
    latency_sec: float
    run_id: str | None = None


class FeedbackRequest(BaseModel):
    """Payload for `POST /feedback` to log user ratings onto a LangSmith trace."""

    run_id: str = Field(..., description="LangSmith run UUID returned by POST /query.")
    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="User rating (1.0 = thumbs up, 0.0 = thumbs down).",
    )
    comment: str | None = Field(default=None, max_length=1000)
    key: str = Field(default="user_feedback")

    @field_validator("run_id", "key")
    @classmethod
    def validate_non_empty_feedback_fields(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned


class FeedbackResponse(BaseModel):
    """Confirmation returned after recording user feedback in LangSmith."""

    status: str
    run_id: str
    key: str
    score: float


class HealthResponse(BaseModel):
    """Service liveness and active model configuration summary."""

    status: str
    groq_model: str
    gemini_fallback_model: str
    embedding_model: str
