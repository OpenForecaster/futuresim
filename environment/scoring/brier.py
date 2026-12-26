"""
Brier Skill Score for free-form outcome prediction.

Score = 1 - Σ(p_i - y_i)²

Where:
- Sum is over {named outcomes} ∪ {truth}
- p_i = probability assigned (0 if outcome not named)
- y_i = 1 if outcome is truth, 0 otherwise. Every named outcome is matched against the
  truth; if several match, only the highest-probability one gets y_i = 1.

Properties:
- Higher is better. **Skill = 1 − Brier** lies in **[-1, 1]** for a proper simplex distribution
  (non‑negative probs, sum ≤ 1) over the scored outcomes; worst calibrated cases often approach **−1**.
- 0 = no information baseline (abstainer)
- Proper scoring rule
- No overconfidence incentive
"""

from .base import BaseScorer, DailyPrediction


class BrierScorer(BaseScorer):
    """
    Brier Skill Score. Default scorer for free-form prediction.
    
    Standard multi-class Brier over {named outcomes} ∪ {truth},
    converted to skill score (1 - Brier) so higher is better.
    
    Key: if truth not in named outcomes, we include it with p=0.
    """
    
    higher_is_better = True
    
    def score_prediction(
        self, 
        pred: DailyPrediction, 
        ground_truth: str, 
        matcher=None,
        question_id: str = None,
        question_title: str = None
    ) -> float:
        """
        Compute Brier Skill Score.
        
        Score = 1 - Σ(p_i - y_i)² over {named outcomes} ∪ {truth}
        """
        brier = 0.0
        matched_outcome = self._get_matched_outcome(pred, ground_truth, matcher, question_id, question_title)
        
        # Sum over named outcomes
        for outcome, prob in pred.outcomes.items():
            y = 1.0 if outcome == matched_outcome else 0.0
            brier += (prob - y) ** 2
        
        # If truth not in named outcomes, include it with p=0
        if matched_outcome is None:
            brier += (0.0 - 1.0) ** 2  # = 1
        
        return 1.0 - brier


default_scorer = BrierScorer()

