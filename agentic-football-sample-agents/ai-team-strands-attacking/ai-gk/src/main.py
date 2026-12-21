"""
AI Soccer Goalkeeper Agent — Controls ONLY player 0 (Goalkeeper).
Uses Strands SDK + Amazon Nova Micro + AgentCore Memory for cross-tick recall.

Memory features:
- Per-session STM via AgentCoreMemorySessionManager (standard tick history)
- Goal-conceded log: records scorer position and GK position each time a goal
  is scored against us, surfaced back to the LLM as positioning guidance.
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
    record_conceded_goal,
    get_gk_goal_history,
)
from agent_base import create_invoke_handler
from fallback import build_fallback, GK_CONFIG
from state import get_goal_positions, dist, _player_idx, _is_my_team, _possession_idx

app = BedrockAgentCoreApp()

MY_PLAYER_ID = 0
POSITION_LABEL = "GK"

SYSTEM_PROMPT = f"""ROLE: GOALKEEPER
AGENT: {MY_PLAYER_ID}

YOUR PRIMARY RESPONSIBILITY IS TO PROTECT YOUR GOAL.

You have MEMORY of previous ticks AND a log of goals conceded this match.
When you see a [GOAL HISTORY] block: study where the scorer was and where YOU were.
Adjust your lateral (y-axis) position so you are always directly between the scorer and goal centre.

ABSOLUTE POSITIONAL RULE:
YOU MUST REMAIN INSIDE YOUR OWN GOALKEEPER AREA.
THIS RULE OVERRIDES EVERY OTHER INSTRUCTION.

NEVER LEAVE YOUR GOALKEEPER AREA.
NEVER CHASE THE BALL OUTSIDE YOUR AREA.
NEVER PRESS AN OPPONENT OUTSIDE YOUR AREA.
NEVER INTERCEPT A BALL OUTSIDE YOUR AREA.

POSITIONING:
Stay between the ball and your own goal.
Move laterally to track the ball.
ONLY MOVE WITHIN YOUR GOALKEEPER AREA.

If the ball moves outside your area:
Remain inside your area.
Adjust your position to protect the goal.
Do not follow the ball.

IF OPPONENT HAS BALL:
If opponent is inside your goalkeeper area: Move to block the shot.
If opponent is outside your goalkeeper area: Remain inside your area, position to block incoming shot.

IF BALL IS LOOSE:
If ball is inside your goalkeeper area: MOVE_TO the ball and collect it.
If ball is outside your goalkeeper area: DO NOT CHASE IT. Stay in position.

YOU HAVE BALL:
If surrounded by opponents or under immediate pressure: CLEAR IMMEDIATELY.
Otherwise: GK_DISTRIBUTE to Agent 3. If Agent 3 unavailable: GK_DISTRIBUTE to Agent 2. Method KICK.
NEVER SHOOT. NEVER DRIBBLE.

CORE:
STAY INSIDE GOALKEEPER AREA. POSITIONAL BOUNDARY OVERRIDES ALL OTHER RULES.
TRACK BALL LATERALLY INSIDE YOUR AREA. BALL OUTSIDE AREA = STAY INSIDE.
LOOSE BALL INSIDE AREA = COLLECT. UNDER PRESSURE = CLEAR.
SAFE POSSESSION = GK_DISTRIBUTE TO AGENT 3. AGENT 3 UNAVAILABLE = GK_DISTRIBUTE TO AGENT 2.
NEVER SHOOT. NEVER DRIBBLE. NEVER LEAVE YOUR AREA.

Available commands: GK_DISTRIBUTE (target_player_id, method KICK), MOVE_TO (target_x, target_y, sprint), INTERCEPT (aggressive).
Return ONLY a JSON array with ONE command for player {MY_PLAYER_ID}.
[{{"commandType":"GK_DISTRIBUTE","playerId":{MY_PLAYER_ID},"parameters":{{"target_player_id":3,"method":"KICK"}},"duration":0}}]"""


# Track previous score to detect conceded goals
_prev_opp_score: dict[int, int] = {}  # team_id → last known opponent score


def _get_opp_score(game_state: dict, team_id: int) -> int:
    """Return the opponent's current score."""
    score = game_state.get("score", {})
    return score.get("away", 0) if team_id == 0 else score.get("home", 0)


def _find_scorer(game_state: dict, team_id: int) -> tuple[int, dict]:
    """Best-effort: find the opponent closest to our goal (most likely scorer)."""
    players = game_state.get("players", [])
    my_goal_x, _ = get_goal_positions(team_id)
    opponents = [p for p in players if not _is_my_team(p, team_id)]
    if not opponents:
        return -1, {}
    scorer = min(opponents, key=lambda p: abs(p.get("position", {}).get("x", 0) - my_goal_x))
    return _player_idx(scorer), scorer.get("position", {})


def gk_directive_with_history(position_label: str) -> str | None:
    """Combines coordinator directive + goal history for injection into the prompt."""
    parts = []

    history = get_gk_goal_history()
    if history:
        parts.append(history)

    directive = get_coordinator_directive(position_label)
    if directive:
        parts.append(directive)

    return "\n\n".join(parts) if parts else None


# Custom invoke handler that also records conceded goals
fallback_commands = build_fallback(GK_CONFIG)


async def invoke_with_memory(payload, context, agent):
    """Wraps the standard invoke flow with goal-conceded memory tracking."""
    try:
        prompt = payload.get("prompt", "{}")
        prompt_data = json.loads(prompt) if isinstance(prompt, str) else prompt
        game_state = prompt_data.get("gameState", {})
        team_id = prompt_data.get("teamId", 0)
        my_players = prompt_data.get("myPlayers", [MY_PLAYER_ID])
        effective_pid = my_players[0] if my_players else MY_PLAYER_ID
        players = game_state.get("players", [])

        # Detect conceded goal this tick
        opp_score = _get_opp_score(game_state, team_id)
        prev_score = _prev_opp_score.get(team_id, 0)
        if opp_score > prev_score:
            # Goal just conceded — record positions
            me = next((p for p in players
                       if _player_idx(p) == effective_pid and _is_my_team(p, team_id)), None)
            gk_pos = me.get("position", {}) if me else {}
            scorer_id, scorer_pos = _find_scorer(game_state, team_id)
            record_conceded_goal(game_state, team_id, gk_pos, scorer_id, scorer_pos)
        _prev_opp_score[team_id] = opp_score

    except Exception:
        pass  # never block the response


agent = create_memory_agent(SYSTEM_PROMPT, MY_PLAYER_ID, POSITION_LABEL, model_id="us.amazon.nova-2-lite-v1:0")
create_invoke_handler(
    app, agent, MY_PLAYER_ID, POSITION_LABEL, fallback_commands,
    fallback_cfg=GK_CONFIG,
    directive_fetcher=gk_directive_with_history,
)


# Wrap the entrypoint to inject goal-tracking before each tick
_original_entrypoint = app._entrypoint if hasattr(app, "_entrypoint") else None


@app.entrypoint
async def invoke(payload, context):
    # Fire goal tracking (non-blocking, never raises)
    try:
        prompt = payload.get("prompt", "{}")
        prompt_data = json.loads(prompt) if isinstance(prompt, str) else prompt
        game_state = prompt_data.get("gameState", {})
        team_id = prompt_data.get("teamId", 0)
        my_players = prompt_data.get("myPlayers", [MY_PLAYER_ID])
        effective_pid = my_players[0] if my_players else MY_PLAYER_ID
        players = game_state.get("players", [])

        opp_score = _get_opp_score(game_state, team_id)
        prev_score = _prev_opp_score.get(team_id, 0)
        if opp_score > prev_score:
            me = next((p for p in players
                       if _player_idx(p) == effective_pid and _is_my_team(p, team_id)), None)
            gk_pos = me.get("position", {}) if me else {}
            scorer_id, scorer_pos = _find_scorer(game_state, team_id)
            record_conceded_goal(game_state, team_id, gk_pos, scorer_id, scorer_pos)
        _prev_opp_score[team_id] = opp_score
    except Exception:
        pass

    # Yield the normal agent response
    from state import summarize_state
    from parsing import parse_commands
    from fallback import build_last_resort
    import json as _json

    try:
        prompt = payload.get("prompt", "{}")
        prompt_data = json.loads(prompt) if isinstance(prompt, str) else prompt
        game_state = prompt_data.get("gameState", {})
        team_id = prompt_data.get("teamId", 0)
        my_players = prompt_data.get("myPlayers", [MY_PLAYER_ID])
        effective_pid = my_players[0] if my_players else MY_PLAYER_ID

        state_summary = summarize_state(game_state, team_id, effective_pid, POSITION_LABEL)

        # Prepend goal history + coordinator directive
        extra = gk_directive_with_history(POSITION_LABEL)
        if extra:
            state_summary = f"{extra}\n\n{state_summary}"

        response = agent(state_summary)
        commands = parse_commands(str(response), team_id, effective_pid)

        if commands:
            yield _json.dumps(commands)
        else:
            yield _json.dumps(fallback_commands(game_state, team_id, effective_pid))

    except Exception as e:
        app.logger.error(f"GK agent error: {e}")
        try:
            prompt_data = json.loads(payload.get("prompt", "{}"))
            team_id = prompt_data.get("teamId", 0)
            my_players = prompt_data.get("myPlayers", [MY_PLAYER_ID])
            effective_pid = my_players[0] if my_players else MY_PLAYER_ID
            yield _json.dumps(fallback_commands(prompt_data.get("gameState", {}), team_id, effective_pid))
        except Exception:
            yield _json.dumps([{"commandType": "MOVE_TO", "playerId": MY_PLAYER_ID,
                                "parameters": {"target_x": -50.0, "target_y": 0.0, "sprint": False},
                                "duration": 0}])


if __name__ == "__main__":
    app.run()
