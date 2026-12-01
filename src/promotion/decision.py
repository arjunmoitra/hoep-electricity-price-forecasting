"""
The promotion rule itself, as a pure function with no MLflow/Spark
dependency -- isolated like this specifically so the rule's logic (not just
its plumbing) is unit tested directly.

Rule, per PLAN.md: a challenger replaces the champion only if it beats BOTH
the champion AND the IESO predispatch benchmark on RMSE. If there is no
champion yet (first model for this horizon), it becomes champion only if it
beats predispatch -- there's nothing else to compare it against.

Known limitation, disclosed rather than hidden (see PLAN.md Phase 3 section):
the challenger's test_rmse and the champion's test_rmse were computed on
DIFFERENT evaluation windows (the champion's, from whenever it was last
trained, is an older and shorter history; the challenger's is the latest
retrain's newer, longer one). Comparing them directly is standard practice
for a weekly shadow-retrain-vs-recorded-baseline setup, but it is not a
perfectly fair same-period comparison -- that level of rigor is what Phase
5's rolling live monitoring (scored against a single shared window once the
Phase 4 forecasts table exists) is for. The predispatch comparison, by
contrast, IS apples-to-apples: it's always computed over the challenger's
own test window specifically so that half of the rule is airtight.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PromotionDecision:
    promote: bool
    beats_predispatch: bool
    beats_champion: bool
    reason: str


def decide_promotion(
    challenger_test_rmse: float,
    champion_test_rmse: float | None,
    predispatch_benchmark_rmse: float,
) -> PromotionDecision:
    if predispatch_benchmark_rmse != predispatch_benchmark_rmse:  # NaN
        return PromotionDecision(
            promote=False,
            beats_predispatch=False,
            beats_champion=False,
            reason="no predispatch benchmark could be computed for this window (no matched hours) -- cannot promote without it",
        )

    beats_predispatch = challenger_test_rmse < predispatch_benchmark_rmse

    if champion_test_rmse is None:
        beats_champion = True  # nothing to beat
        promote = beats_predispatch
        reason = (
            f"no current champion for this horizon -- becomes champion because it "
            f"{'beats' if beats_predispatch else 'does not beat'} predispatch "
            f"({challenger_test_rmse:.3f} vs {predispatch_benchmark_rmse:.3f} RMSE)"
        )
        return PromotionDecision(promote, beats_predispatch, beats_champion, reason)

    beats_champion = challenger_test_rmse < champion_test_rmse
    promote = beats_predispatch and beats_champion
    reason = (
        f"challenger={challenger_test_rmse:.3f} champion={champion_test_rmse:.3f} "
        f"predispatch={predispatch_benchmark_rmse:.3f} RMSE -- "
        f"{'promoted' if promote else 'not promoted'} "
        f"(beats_champion={beats_champion}, beats_predispatch={beats_predispatch})"
    )
    return PromotionDecision(promote, beats_predispatch, beats_champion, reason)
