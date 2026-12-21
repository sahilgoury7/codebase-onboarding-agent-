"""LangSmith Prompt Hub push/pull helpers for versioning & Playground testing."""

import argparse
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langsmith import Client
from langsmith.run_trees import get_cached_client

from src.config import configure_langsmith
from src.graph.nodes import AGENT_SYSTEM_PROMPT, ANSWER_SYSTEM_PROMPT

AGENT_PROMPT_ID = "codebase-onboarding-agent-system"
ANSWER_PROMPT_ID = "codebase-onboarding-answer-system"


def build_agent_prompt_template() -> ChatPromptTemplate:
    """Wrap `AGENT_SYSTEM_PROMPT` in a ChatPromptTemplate for LangSmith Prompt Hub / Playground."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", AGENT_SYSTEM_PROMPT),
            ("placeholder", "{messages}"),
        ]
    )


def build_answer_prompt_template() -> ChatPromptTemplate:
    """Wrap `ANSWER_SYSTEM_PROMPT` in a ChatPromptTemplate for LangSmith Prompt Hub / Playground."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", ANSWER_SYSTEM_PROMPT),
            ("placeholder", "{messages}"),
        ]
    )


def push_prompts_to_langsmith(client: Client | None = None) -> dict[str, str]:
    """Push agent and answer prompt templates to LangSmith Prompt Hub and return their URLs."""
    ls_client = client or get_cached_client()
    agent_url = ls_client.push_prompt(
        AGENT_PROMPT_ID,
        object=build_agent_prompt_template(),
        description="System prompt for Codebase Onboarding Agent exploration loop.",
        tags=["codebase-onboarding", "agent"],
    )
    answer_url = ls_client.push_prompt(
        ANSWER_PROMPT_ID,
        object=build_answer_prompt_template(),
        description="Strict grounded synthesis prompt with inline [file:Lstart-Lend] citations.",
        tags=["codebase-onboarding", "answer"],
    )
    return {
        AGENT_PROMPT_ID: str(agent_url),
        ANSWER_PROMPT_ID: str(answer_url),
    }


def pull_prompt_from_langsmith(prompt_identifier: str, client: Client | None = None) -> Any:
    """Pull a versioned prompt template (optionally pinned with `:commit_hash`) from LangSmith."""
    ls_client = client or get_cached_client()
    return ls_client.pull_prompt(prompt_identifier)


def main() -> int:
    """CLI helper to push local prompts into LangSmith Prompt Hub."""
    parser = argparse.ArgumentParser(description="Push or pull LangSmith prompts.")
    parser.add_argument("--pull", type=str, default=None, help="Optional prompt identifier to pull.")
    args = parser.parse_args()

    if not configure_langsmith():
        raise RuntimeError("LangSmith API key and LANGSMITH_TRACING=true must be configured.")

    if args.pull:
        prompt = pull_prompt_from_langsmith(args.pull)
        print(f"Pulled '{args.pull}': input_variables={getattr(prompt, 'input_variables', [])}")
        return 0

    urls = push_prompts_to_langsmith()
    for name, url in urls.items():
        print(f"Pushed '{name}' -> {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
