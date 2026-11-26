"""
=============================================================================
CodeAlpha Artificial Intelligence Internship - Task 2
FAQ Engine Module
=============================================================================
Provides the TextPreprocessor, FAQChatbotEngine, and backward-compatible
FAQBot class for use in scripts, notebooks, and unit tests.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
from app import TextPreprocessor, FAQChatbotEngine


class FAQBot:
    """Backward-compatible wrapper around FAQChatbotEngine."""

    def __init__(self, path="faqs.json", threshold=0.20):
        self.engine = FAQChatbotEngine(Path(path), confidence_threshold=threshold)
        self.faqs = self.engine.faqs
        self.topic = self.engine.topic
        self.threshold = threshold

    def match(self, query: str, top_k=3):
        match, score, alts = self.engine.find_match(query, top_k=top_k)
        if match is None:
            return []
        return [(match, score)]

    def answer(self, query: str) -> Dict:
        resp = self.engine.generate_response(query)
        return {
            "answer": resp["answer"],
            "matched": resp["matched_question"],
            "score": resp["confidence_score"],
            "alternatives": resp["alternatives"],
            "is_confident": resp["is_confident"],
        }


def preprocess(text: str) -> str:
    """Utility function for text preprocessing."""
    processor = TextPreprocessor()
    return processor.preprocess(text)
