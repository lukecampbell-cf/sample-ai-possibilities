"""Async background LLM tactical advisor.

Runs a Bedrock Nova Micro call in a background thread every N ticks.
The deterministic decision logic reads `get_tactics()` on every tick — this
returns instantly from a cached dict that the background thread updates.

No per-tick latency cost. The LLM influence is delayed by 1-2 ticks at most.

Usage in an agent's main.py:

    from tactical_advisor import TacticalAdvisor

    advisor = TacticalAdvisor(
        position_label="FWD1",
        check_every=10,
        model_id="us.amazon.nova-micro-v1:0",
    )

    def decide(game_state, team_id, my_player_id):
        tactics = advisor.get_tactics(game_state, team_id, my_player_id)
        # tactics is a dict like:
        # {"press_range": 8, "shoot_power_bias": 0.0, "target_y_bias": 0, "priority": "shoot"}
        ...
"""

import json
import os
import threading
import logging
from typing import Optional

_logger = logging.getLogger(__name__)

# Default tactical parameters — these are what agents use if no LLM adjustment
DEFAULT_TACTICS = {
    "press_range": 8.0,
    "press_intensity": 0.7,
    "shoot_power_bias": 0.0,      # added to calculated power (clamped 0-1)
    "target_y_bias": 0.0,         # shift default positioning y
    "preferred_target": None,     # override pass target (2, 3, or 4)
    "priority": "default",        # "shoot", "pass", "press", "hold" — general hint
    "instruction": "",            # raw coach instruction text
}

ADVISOR_PROMPT = """You are a tactical advisor for a 5v5 soccer agent ({position}).
The coach has given this instruction: "{instruction}"
Current game state summary: score {score}, time {time}s, ball at ({ball_x:.0f},{ball_y:.0f}).

Based on the coach instruction and game situation, output a JSON object adjusting these parameters:
- press_range: float 5-15 (how close before pressing, lower=less pressing)
- press_intensity: float 0.3-0.9
- shoot_power_bias: float -0.2 to 0.2 (added to shot power)
- target_y_bias: float -10 to 10 (shift positioning left/right)
- preferred_target: int 2,3,4 or null (force pass to specific player)
- priority: "shoot"|"pass"|"press"|"hold"|"default"

Return ONLY the JSON object, no other text.
Example: {{"press_range":10,"press_intensity":0.7,"shoot_power_bias":0.0,"target_y_bias":0,"preferred_target":null,"priority":"default"}}"""


class TacticalAdvisor:
    """Background LLM advisor that updates tactical parameters every N ticks."""

    def __init__(
        self,
        position_label: str,
        check_every: int = 10,
        model_id: str = "us.amazon.nova-micro-v1:0",
    ):
        self.position_label = position_label
        self.check_every = check_every
        self.model_id = model_id
        self._tactics = dict(DEFAULT_TACTICS)
        self._tick_count = 0
        self._lock = threading.Lock()
        self._pending = False
        self._coach_instruction = ""

    def get_tactics(self, game_state: dict, team_id: int, my_player_id: int) -> dict:
        """Called every tick. Returns cached tactics instantly.
        
        Triggers a background LLM call every N ticks if a coach instruction exists.
        """
        self._tick_count += 1

        # Check for coach instruction from environment or memory
        instruction = os.environ.get("COACH_INSTRUCTION", "")
        if instruction:
            self._coach_instruction = instruction

        # Every N ticks, fire background LLM if we have an instruction
        if (self._tick_count % self.check_every == 0
                and self._coach_instruction
                and not self._pending):
            self._pending = True
            thread = threading.Thread(
                target=self._background_update,
                args=(game_state, team_id),
                daemon=True,
            )
            thread.start()

        with self._lock:
            return dict(self._tactics)

    def set_instruction(self, instruction: str):
        """Manually set a coach instruction (alternative to env var)."""
        self._coach_instruction = instruction

    def _background_update(self, game_state: dict, team_id: int):
        """Run in background thread — calls LLM and updates cached tactics."""
        try:
            from strands.models import BedrockModel

            score = game_state.get("score", {})
            ball = game_state.get("ball", {}).get("position", {})
            game_time = game_state.get("gameTime", 0)

            prompt = ADVISOR_PROMPT.format(
                position=self.position_label,
                instruction=self._coach_instruction,
                score=f"{score.get('home',0)}-{score.get('away',0)}",
                time=game_time,
                ball_x=ball.get("x", 0),
                ball_y=ball.get("y", 0),
            )

            model = BedrockModel(model_id=self.model_id)
            response = model.converse([{"role": "user", "content": [{"text": prompt}]}])

            # Extract text from response
            output = response.get("output", {})
            message = output.get("message", {})
            content = message.get("content", [])
            text = ""
            for block in content:
                if "text" in block:
                    text = block["text"]
                    break

            if text:
                # Parse JSON from response
                start = text.find("{")
                end = text.rfind("}") + 1
                if start >= 0 and end > start:
                    new_tactics = json.loads(text[start:end])
                    # Validate and merge with defaults
                    with self._lock:
                        for key in DEFAULT_TACTICS:
                            if key in new_tactics and key != "instruction":
                                self._tactics[key] = new_tactics[key]
                        self._tactics["instruction"] = self._coach_instruction
                    _logger.info(f"{self.position_label} tactics updated: {new_tactics}")

        except ImportError:
            _logger.debug("strands not available — tactical advisor disabled")
        except Exception as e:
            _logger.debug(f"{self.position_label} advisor error: {e}")
        finally:
            self._pending = False
