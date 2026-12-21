"""
AI Soccer Forward 1 Agent — Controls ONLY player 3 (Main Striker).
Uses Strands SDK + Amazon Nova Micro + AgentCore Memory.

Memory features:
- Per-session STM for cross-tick context
- Shot outcome log: records each shot taken and its result (GOAL/SAVED/BLOCKED/MISSED)
  so the LLM can learn which positions and power levels produce goals.
"""

import json
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "lib"))
from _bootstrap import setup_lib_path; setup_lib_path(__file__)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from memory_agent_base import (
    create_memory_agent,
    get_coordinator_directive,
    record_shot,
    resolve_shot_outcome,
    update_last_shot_outcome,
    get_shot_history,
)
from state import get_goal_positions, dist, _player_idx, _is_my_team, _possession_idx, summarize_state
from parsing import parse_commands
from fallback import build_fallback, FWD1_CONFIG

app = BedrockAgentCoreApp()

MY_PLAYER_ID = 3
POSITION_LABEL = "FWD1"

SYSTEM_PROMPT = f"""You are an AI soccer forward controlling ONLY player {MY_PLAYER_ID} (Main Striker) in a 5v5 match. You receive game state each tick and must return commands for YOUR player only.

You have MEMORY of previous ticks AND a shot history log.
When you see a [SHOT HISTORY] block: study which positions, distances and aim locations led to GOAL vs SAVED/BLOCKED.
Use this to choose the best aim_location and power when you shoot.

PRIORITY 1 — YOU HAVE THE BALL:
SHOOT IMMEDIATELY FROM ANY DISTANCE.
Power 0.70. Aim for the corner of the opponent goal away from the goalkeeper.
Use shot history to pick the best corner.
Never PASS. Never DRIBBLE. Never reposition before shooting.

PRIORITY 2 — YOU DO NOT HAVE THE BALL:
CHECK YOUR POSITION FIRST.
IF YOU ARE IN YOUR OWN HALF: MOVE_TO LEFT-CENTRAL ATTACKING SPACE IN THE OPPONENT'S HALF IMMEDIATELY.
IF YOU ARE NEAR ANY CORNER: MOVE_TO LEFT CENTRAL ATTACKING SPACE IN THE OPPONENT'S HALF IMMEDIATELY.
IF YOU ARE IN THE RIGHT HALF OF THE PITCH: MOVE_TO LEFT CENTRAL ATTACKING SPACE IMMEDIATELY.
POSITIONAL RECOVERY OVERRIDES ALL PRESSING AND INTERCEPTION INSTRUCTIONS.

PRIORITY 3 — CORRECT ATTACKING POSITION:
Stay in LEFT-CENTRAL attacking space.
Remain between the halfway line and the opponent penalty area.
Find open space. Do not follow Agent 4. Do not move towards attacking corners.

PRIORITY 4 — DEFENSIVE ACTIONS (ONLY WHEN IN YOUR ASSIGNED ZONE):
If an opponent with the ball is within 15 units: PRESS_BALL.
If the ball is loose within 15 units: MOVE_TO the ball.
Never chase into your own half. Never chase towards any corner.

CORE:
BALL = SHOOT IMMEDIATELY.
NO BALL + WRONG POSITION = MOVE_TO ATTACKING ZONE.
NO BALL + CORRECT POSITION = HOLD ATTACKING SHAPE.
NEVER ENTER YOUR OWN CORNERS. NEVER REMAIN IN YOUR OWN HALF. NEVER PASS.

Available commands: SHOOT (aim_location, power), MOVE_TO (target_x, target_y, sprint), PRESS_BALL (intensity), INTERCEPT (aggressive).
Return ONLY a JSON array with ONE command for player {MY_PLAYER_ID}.
[{{"commandType":"SHOOT","playerId":{MY_PLAYER_ID},"parameters":{{"aim_location":"TL","power":0.70}},"duration":0}}]"""


fallback_commands = build_fallback(FWD1_CONFIG)

# State tracking across ticks
_prev_our_score: dict[int, int] = {}
_shot_pending: dict[int, dict | None] = {}  # team_id → pending shot info or None


def _get_our_score(game_state: dict, team_id: int) -> int:
    score = game_state.get("score", {})
    return score.get("home", 0) if team_id == 0 else score.get("away", 0)


def _build_directive(position_label: str) -> str | None:
    """Combine shot history + coordinator directive for prompt injection."""
    parts = []
    history = get_shot_history(position_label)
    if history:
        parts.append(history)
    directive = get_coordinator_directive(position_label)
    if directive:
        parts.append(directive)
    return "\n\n".join(parts) if parts else None


agent = create_memory_agent(SYSTEM_PROMPT, MY_PLAYER_ID, POSITION_LABEL, model_id="us.amazon.nova-pro-v1:0")


@app.entrypoint
async def invoke(payload, context):
    try:
        prompt = payload.get("prompt", "{}")
        prompt_data = json.loads(prompt) if isinstance(prompt, str) else prompt
        game_state = prompt_data.get("gameState", {})
        team_id = prompt_data.get("teamId", 0)
        my_players = prompt_data.get("myPlayers", [MY_PLAYER_ID])
        effective_pid = my_players[0] if my_players else MY_PLAYER_ID
        players = game_state.get("players", [])

        # --- Resolve pending shot outcome from last tick ---
        pending = _shot_pending.get(team_id)
        if pending:
            outcome = resolve_shot_outcome(
                POSITION_LABEL, game_state, team_id,
                _prev_our_score.get(team_id, 0),
            )
            update_last_shot_outcome(POSITION_LABEL, outcome)
            app.logger.info(f"{POSITION_LABEL}: shot outcome → {outcome}")
            _shot_pending[team_id] = None

        # Update score tracker
        _prev_our_score[team_id] = _get_our_score(game_state, team_id)

        # --- Build state summary with shot history prepended ---
        state_summary = summarize_state(game_state, team_id, effective_pid, POSITION_LABEL)
        extra = _build_directive(POSITION_LABEL)
        if extra:
            state_summary = f"{extra}\n\n{state_summary}"

        # --- Call LLM ---
        response = agent(state_summary)
        commands = parse_commands(str(response), team_id, effective_pid)

        if not commands:
            commands = fallback_commands(game_state, team_id, effective_pid)

        # --- If a SHOOT command was chosen, record it for outcome tracking ---
        for cmd in commands:
            if cmd.get("commandType") == "SHOOT":
                me = next((p for p in players
                           if _player_idx(p) == effective_pid and _is_my_team(p, team_id)), None)
                if me:
                    pos = me.get("position", {})
                    _, opp_goal_x = get_goal_positions(team_id)
                    d = abs(pos.get("x", 0) - opp_goal_x)
                    params = cmd.get("parameters", {})
                    record_shot(
                        position_label=POSITION_LABEL,
                        player_id=effective_pid,
                        shot_pos=pos,
                        aim_location=params.get("aim_location", "CENTER"),
                        power=params.get("power", 0.7),
                        dist_to_goal=d,
                        game_time=game_state.get("gameTime", 0),
                    )
                    _shot_pending[team_id] = {"tick": game_state.get("gameTime", 0)}
                break

        yield json.dumps(commands)

    except Exception as e:
        app.logger.error(f"{POSITION_LABEL} agent error: {e}")
        try:
            prompt_data = json.loads(payload.get("prompt", "{}"))
            gs = prompt_data.get("gameState", {})
            tid = prompt_data.get("teamId", 0)
            pids = prompt_data.get("myPlayers", [MY_PLAYER_ID])
            yield json.dumps(fallback_commands(gs, tid, pids[0] if pids else MY_PLAYER_ID))
        except Exception:
            yield json.dumps([{"commandType": "MOVE_TO", "playerId": MY_PLAYER_ID,
                               "parameters": {"target_x": 30.0, "target_y": -5.0, "sprint": True},
                               "duration": 0}])


if __name__ == "__main__":
    app.run()
