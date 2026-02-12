"""
Feedback store: when you provide the correct answer for a query, we use it to improve retrieval (retraining).
Stored (query, correct_answer) pairs refine the retrieval query and can be added as synthetic chunks to the index.
"""
from .store import FeedbackStore

__all__ = ["FeedbackStore"]
