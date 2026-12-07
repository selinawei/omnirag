"""Systems under evaluation: OmniRAG, the two single-call baselines, RAGFlow (Baseline 1) and the framework baselines
(LlamaIndex, LightRAG)."""

from eval.systems.base import System, SystemOutput

# ragflow: RAGFlow naive (Baseline 1); ragflow_agentic: its agentic mode, a secondary row (both can run under one label)
# llamaindex_vector / llamaindex_sql / lightrag: off-the-shelf frameworks on the same local model and embeddings
# (optional extras `llamaindex` and `lightrag`; eval/systems/llamaindex_rag.py, eval/systems/lightrag_rag.py)
SYSTEM_NAMES = ("omnirag", "fullread", "bm25rag", "ragflow", "ragflow_agentic", "llamaindex_vector", "llamaindex_sql",
                "lightrag")  # fmt: skip

__all__ = ["SYSTEM_NAMES", "System", "SystemOutput"]
