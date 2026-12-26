"""
Base classes and dataclasses for scoring.

To implement a new scoring function:
1. Subclass `BaseScorer`
2. Implement `compute_score()` and `score_prediction()`
3. Add to __init__.py exports

See `brier.py` and `log_score.py` for examples.
"""

import math
from abc import ABC, abstractmethod
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from datetime import date


def normalize_outcome(s: str) -> str:
    """Normalize outcome strings for matcher-free comparison (lowercase, no spaces)."""
    return s.lower().replace(" ", "").strip()


@dataclass
class DailyPrediction:
    """A single prediction made by an agent on a specific day."""
    agent_id: str
    question_id: str
    day: date
    outcomes: Dict[str, float]  # {outcome_str: probability}
    
    def get_prob(self, outcome: str) -> float:
        """Get probability for a specific outcome, 0 if not predicted."""
        return self.outcomes.get(outcome, 0.0)
    
    @property
    def total_prob(self) -> float:
        return sum(self.outcomes.values())


@dataclass
class PredictionHistory:
    """Track all predictions for a question."""
    question_id: str
    start_date: date
    resolution_date: date
    
    # agent_id -> list of predictions (one per day they predicted)
    predictions: Dict[str, List[DailyPrediction]] = field(default_factory=dict)
    
    def add_prediction(self, pred: DailyPrediction):
        if pred.agent_id not in self.predictions:
            self.predictions[pred.agent_id] = []
        self.predictions[pred.agent_id].append(pred)
    
    def get_latest_prediction(self, agent_id: str) -> Optional[DailyPrediction]:
        """Get agent's most recent prediction."""
        if agent_id not in self.predictions or not self.predictions[agent_id]:
            return None
        return self.predictions[agent_id][-1]
    
    def get_all_current_predictions(self) -> Dict[str, DailyPrediction]:
        """Get each agent's current (latest) prediction."""
        return {
            agent_id: preds[-1] 
            for agent_id, preds in self.predictions.items() 
            if preds
        }
    
    def get_prediction_as_of(self, agent_id: str, target_date: date) -> Optional[DailyPrediction]:
        """
        Get agent's active prediction as of target_date (carry-forward).
        Returns None if agent hadn't predicted by target_date.
        """
        if agent_id not in self.predictions:
            return None
        
        # Find latest prediction on or before target_date
        latest = None
        for pred in self.predictions[agent_id]:
            if pred.day <= target_date:
                latest = pred
            else:
                break  # Predictions are chronological
        return latest
    
    def total_days(self) -> int:
        return (self.resolution_date - self.start_date).days + 1


@dataclass
class QuestionResult:
    """Final scores for a resolved question."""
    question_id: str
    ground_truth: str
    agent_scores: Dict[str, float]  # agent_id -> final time-weighted peer score
    aggregate_at_resolution: Dict[str, float]


def matched_outcomes(
    pred: DailyPrediction,
    ground_truth: str,
    matcher=None,
    question_id: str = None,
    question_title: str = None,
) -> List[str]:
    """
    Listed outcomes that match the ground truth. With a matcher, every outcome goes to the
    LLM (no exact-string shortcut, even for identical strings). If the LLM matches none of
    them, or there is no matcher (e.g. Metaculus), fall back to normalized exact comparison.
    """
    llm_matches = [
        outcome for outcome in pred.outcomes
        if matcher and matcher.is_equivalent(outcome, ground_truth,
                                             question_id=question_id, question_title=question_title,
                                             match_type="check_guess")
    ]
    return llm_matches or [
        outcome for outcome in pred.outcomes
        if normalize_outcome(outcome) == normalize_outcome(ground_truth)
    ]


class BaseScorer(ABC):
    """
    Abstract base class for scoring functions.
    
    Subclass this to implement new scoring rules. Key methods:
    - `score_prediction()`: Score a prediction against ground truth
    - `peer_score()`: Convert raw scores to relative peer scores
    
    Properties a proper scorer should have:
    - Honest reporting maximizes expected score
    - No incentive for overconfidence on named outcomes
    """
    
    # Whether higher scores are better (True) or lower (False)
    higher_is_better: bool = True
    
    @abstractmethod
    def score_prediction(
        self, 
        pred: DailyPrediction, 
        ground_truth: str, 
        matcher=None,
        **kwargs
    ) -> float:
        """
        Score a prediction against the ground truth.
        
        Args:
            pred: The prediction to score
            ground_truth: The actual outcome
            matcher: Optional AnswerMatcher for semantic matching
            
        Returns:
            Raw score (interpretation depends on scorer)
        """
        pass
    
    def peer_score(self, my_score: float, others_scores: List[float]) -> float:
        """
        Compute peer score: how much better than average.
        
        Returns 100 × (my_score - mean(others_scores)) if higher_is_better,
        or 100 × (mean(others_scores) - my_score) if lower is better.
        
        Positive = better than peers. Mean peer score = 0.
        """
        if not others_scores:
            return 0.0
        avg_others = sum(others_scores) / len(others_scores)
        
        if self.higher_is_better:
            return 100 * (my_score - avg_others)
        else:
            return 100 * (avg_others - my_score)
    
    def _get_matched_outcome(
        self,
        pred: DailyPrediction,
        ground_truth: str,
        matcher=None,
        question_id: str = None,
        question_title: str = None
    ) -> Optional[str]:
        """
        Return the listed outcome credited as the ground truth, or None if nothing matches.
        Among ``matched_outcomes`` the highest-probability one wins (so mass split across
        spellings of the truth is credited at its largest piece).
        """
        matches = matched_outcomes(pred, ground_truth, matcher, question_id, question_title)
        return max(matches, key=pred.outcomes.get, default=None)


def compute_aggregate(predictions: List[DailyPrediction]) -> Dict[str, float]:
    """
    Compute aggregate probability distribution from multiple predictions.
    Simple average across agents, per outcome.
    """
    if not predictions:
        return {}
    
    # Collect all outcomes
    all_outcomes = set()
    for pred in predictions:
        all_outcomes.update(pred.outcomes.keys())
    
    # Average probability per outcome
    aggregate = {}
    for outcome in all_outcomes:
        probs = [pred.get_prob(outcome) for pred in predictions]
        aggregate[outcome] = sum(probs) / len(predictions)
    
    return aggregate
