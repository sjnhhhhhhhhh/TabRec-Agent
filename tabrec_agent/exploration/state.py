from typing import TypedDict

from tabrec_agent.schemas import (
    ExplorationReport,
    ExplorationRequest,
    ExplorerAction,
    ExplorerObservation,
    MainAgentConfig,
)


class SpreadsheetExplorerState(TypedDict, total=False):
    request: ExplorationRequest
    config: MainAgentConfig
    skill_prompt: str
    step: int
    render_count: int
    pending_action: ExplorerAction
    observations: list[ExplorerObservation]
    report: ExplorationReport
    errors: list[str]
