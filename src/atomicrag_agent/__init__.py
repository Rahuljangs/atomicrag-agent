"""Bounded, provider-neutral retrieval orchestration."""
from .agent import AgentError, RetrievalAgent
from .models import AgentConfig, Assessment, Attempt, Draft, Evidence, Failure, RetrievalPlan, RunResult
from .protocols import Answerer, Planner, Retriever, SufficiencyEvaluator

__version__ = "0.1.0"
__all__ = ["RetrievalAgent", "AgentError", "AgentConfig", "Assessment", "Attempt", "Draft", "Evidence",
           "Failure", "RetrievalPlan", "RunResult", "Answerer", "Planner", "Retriever", "SufficiencyEvaluator"]

