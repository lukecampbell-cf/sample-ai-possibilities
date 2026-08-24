"""
AI Soccer Forward 2 Agent — Controls player 4 (Number 10 / Free Role).
Deterministic logic with async background LLM tactical advisor.
"""

import json
import random
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "lib"))
from _bootstrap import setup_lib_path; setup_lib_path(__file__)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from state import get_goal_positions, dist, _player_idx, _is_my_team, _possession_idx
from tactical_advisor import TacticalAdvisor

app = BedrockAgentCoreApp()

MY_PLAYER_ID = 4
POSITION_LABEL = "FWD2"

advisor = TacticalAdvisor(position_label="FWD2", check_every=10)


def _cmd(cmd_type, params, duration=0):
    return {"commandType": cmd_type, "playerId": MY_PLAYER_ID,
            "parameters": params, "duration": duration}


def decide(game_state, team_id, my_player_id):
    tactics = advisor.get_tactics(game_state, team_id, my_player_id)
    press_range = tactics.get("press_range", 8.0)
    press_intensity = tactics.get("press_intensity", 0.6)
    power_bias = tactics.get("shoot_power_bias", 0.0)
    y_bias = tactics.get("target_y_bias", 0.0)

    ball = game_state.get("ball", {})
    ball_pos = ball.get("position", {"x": 0, "y": 0})
    players = game_state.get("players", [])
    my_goal_x, opp_goal_x = get_goal_positions(team_id)

    me = next((p for p in players
               if _player_idx(p) == my_player_id and _is_my_team(p, team_id)), None)
    if not me:
        return [_cmd("MOVE_TO", {"target_x": opp_goal_x * 0.69, "target_y": 12.0 + y_bias, "sprint": True})]

    pos = me.get("position", {"x": 0, "y": 0})
    d_ball = dist(pos, ball_pos)
    possession_id = _possession_idx(ball)
    ball_is_free = ball.get("isFree", True)
    dist_to_opp_goal = abs(pos.get("x", 0) - opp_goal_x)

    i_have_ball = (
        (possession_id == my_player_id and d_ball < 10.0)
        or (d_ball < 3.0 and not ball_is_free)
        or (d_ball < 1.5)
    )

    # 1. Have ball → shoot immediately from anywhere
    if i_have_ball:
        if dist_to_opp_goal > 55.0:
            aim = "CENTER"
            power = 0.8 + power_bias
        else:
            aim = random.choice(["CENTER", "CENTER", "CENTER", "BL", "BR"])
            power = 0.4 + 0.4 * (dist_to_opp_goal / 55.0) + power_bias
        power = max(0.1, min(1.0, round(power, 2)))
        return [_cmd("SHOOT", {"aim_location": aim, "power": power})]

    # 2. Ball loose and close → intercept
    if d_ball < 10.0 and (ball_is_free or possession_id is None):
        return [_cmd("INTERCEPT", {"aggressive": True}, duration=2)]

    # 3. Opponent has ball very close → press
    if not ball_is_free and possession_id is not None and d_ball < press_range:
        return [_cmd("PRESS_BALL", {"intensity": press_intensity}, duration=2)]

    # 4. Hold the opponent penalty box line, drift left/right to find space
    target_x = opp_goal_x * 0.69
    my_y = pos.get("y", 0)
    if my_y > 5.0:
        target_y = -10.0 + y_bias
    elif my_y < -5.0:
        target_y = 10.0 + y_bias
    else:
        target_y = 12.0 + y_bias
    return [_cmd("MOVE_TO", {"target_x": target_x, "target_y": target_y, "sprint": True})]


@app.entrypoint
async def invoke(payload, context):
    try:
        prompt = payload.get("prompt", "{}")
        prompt_data = json.loads(prompt) if isinstance(prompt, str) else prompt
        game_state = prompt_data.get("gameState", {})
        team_id = prompt_data.get("teamId", 0)
        my_players = prompt_data.get("myPlayers", [MY_PLAYER_ID])
        effective_pid = my_players[0] if my_players else MY_PLAYER_ID
        yield json.dumps(decide(game_state, team_id, effective_pid))
    except Exception:
        yield json.dumps([_cmd("MOVE_TO", {"target_x": 20.0, "target_y": 8.0, "sprint": True})])


if __name__ == "__main__":
    app.run()
