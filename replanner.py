"""
Counterexample-Guided Replanning (plan section 5) -- the mechanism that makes
the LLM load-bearing.

When verify() rejects a proposal, the returned Counterexample (violated
constraint + witness, rendered in natural language by as_prompt_feedback) is
injected back into the proposer's context so it replans conditioned on WHY it
failed, instead of retrying blindly.

Honest positioning (do NOT over-claim): this is the LLM analog of MILP no-good
cuts / CEGAR. Its defensible novelty is (a) natural-language counterexamples,
(b) it works in the incomplete/nl_only regime where a formal cut cannot be
built, (c) zero-shot transfer of the failure lesson across steps and topologies.

The `include_feedback` flag is the ablation switch: True = counterexample_guided,
False = blind_retry. That A/B is how we MEASURE the idea's value.
"""
from __future__ import annotations

from typing import Any

from verifier import Counterexample


def build_replan_prompt(history: list[Any],
                        last_proposal: Any,
                        counterexample: Counterexample,
                        include_feedback: bool = True) -> str:
    """Compose the replan prompt: context + failed proposal + verifier feedback."""
    feedback = counterexample.as_prompt_feedback() if include_feedback else \
        "The previous proposal was rejected. Propose a different action."
    # The running restoration context lives in the proposer's own message
    # thread (llm_proposer.SequentialProposer); this prompt only carries the
    # failed proposal + the verifier's counterexample.
    return (
        f"Your previous proposal was:\n{last_proposal}\n\n"
        f"{feedback}\n"
        "Reply with the SINGLE revised action as one JSON object only."
    )
