"""NOMOS drop-in Physics Plugin for PAN 2 (and any image-to-video world model).

Usage:
    plugin = NOMOSPlugin(client=config.get_client())
    result = plugin.generate(
        user_prompt="The astronaut hits the white golf ball toward the flag on the Moon.",
        scenario_id="lunar_golf",
        seed=1000,
    )
Both Direct PAN 2 and NOMOSPlugin receive the exact same user prompt; NOMOS automatically
composes frozen Physics Cards into timed kinematic waypoints, calls the world model,
verifies the rendered pixels deterministically, and flags violations for PAN-3 post-training.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from . import composer, config, pipeline, scenarios, tracker
from .schemas import PhysicsCard, RolloutAudit, VideoResult


@dataclass
class PluginResult:
    user_prompt: str
    compiled_prompt: str
    cards_used: list[PhysicsCard]
    video: VideoResult
    audit: RolloutAudit
    attempts: int


class NOMOSPlugin:
    """Middleware plugin that grounds any world-model client with frozen Physics Cards + pixel verification."""

    def __init__(self, client=None, max_retries: int = 1):
        self.client = client or config.get_client()
        self.max_retries = max(1, int(max_retries))

    def compile_prompt(
        self,
        scenario_id: str,
        card_a: Optional[PhysicsCard] = None,
        card_b: Optional[PhysicsCard] = None,
    ):
        sc, _ = pipeline.effective_target(scenarios.get_scenario(scenario_id), pipeline._client_backend(self.client))
        ca = card_a or pipeline.reference_card(scenario_id, "A")
        cb = card_b or pipeline.reference_card(scenario_id, "B")
        composed = composer.compose(sc, ca, cb)
        return sc, [ca, cb], composed

    def generate(
        self,
        user_prompt: str,
        scenario_id: str,
        seed: int = 1000,
        starting_image: Optional[str] = None,
        card_a: Optional[PhysicsCard] = None,
        card_b: Optional[PhysicsCard] = None,
    ) -> PluginResult:
        sc, cards, composed = self.compile_prompt(scenario_id, card_a=card_a, card_b=card_b)
        best_vid: Optional[VideoResult] = None
        best_aud: Optional[RolloutAudit] = None
        attempts = 0
        for attempt in range(self.max_retries):
            attempts += 1
            vid = self.client.generate(
                composed.prompt,
                5,
                seed + attempt,
                starting_image=starting_image,
                label=f"{scenario_id}-nomos-plugin-try{attempt + 1}",
            )
            aud = tracker.audit_rollout(
                vid,
                composed.expected_params,
                sc.target.law_type,
                sc.target.primary_param,
                sc.target.calibration,
                label="With NOMOS Plugin",
                track_mode="auto",
            )
            pipeline._write_audit(vid, aud)
            best_vid, best_aud = vid, aud
            if aud.status == "VERIFIED":
                break
        assert best_vid is not None and best_aud is not None
        return PluginResult(
            user_prompt=user_prompt,
            compiled_prompt=composed.prompt,
            cards_used=cards,
            video=best_vid,
            audit=best_aud,
            attempts=attempts,
        )
