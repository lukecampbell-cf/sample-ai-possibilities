"""
AI Soccer Defender Agent — Controls player 1.
LLM-prompted with deterministic fallback for reliability.
"""

import json
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "lib"))
from _bootstrap import setup_lib_path; setup_lib_path(__file__)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from agent_base import create_agent, create_invoke_handler
from fallback import DEF_CONFIG
from state import get_goal_positions, dist, _player_idx, _is_my_team, _possession_idx

app = BedrockAgentCoreApp()

MY_PLAYER_ID = 1
POSITION_LABEL = "DEF"

SYSTEM_PROMPT = f"""You control player {MY_PLAYER_ID} (DEF) in 5v5 soccer. Return ONE JSON command per tick.

STRICT RULES:
- You MUST stay in your own half. NEVER cross the halfway line.
- When hasBall=True: PASS immediately to player 2, 3, or 4 (pick whoever has most space from opponents and no opponents blocking path of pass), type GROUND
- When ball is loose in your half and distBall < 12: INTERCEPT aggressive true
- When opponent has ball in your half and distBall < 15: PRESS_BALL intensity 0.8
- Otherwise: MOVE_TO between ball and your goal (stay ~25% from goal to halfway), tracking ball laterally
- NEVER use MARK or SET_STANCE. NEVER chase ball into opponent half.
- Only INTERCEPT or PRESS when ball is in YOUR half.

Commands:
- PASS: target_player_id (int), type ("GROUND")
- INTERCEPT: aggressive (bool)
- PRESS_BALL: intensity (float 0-1)
- MOVE_TO: target_x (float), target_y (float), sprint (bool)

Format: [{{"commandType":"MOVE_TO","playerId":1,"parameters":{{"target_x":-30.0,"target_y":0.0,"sprint":false}},"duration":0}}]"""


# Deterministic fallback — used when LLM fails or is too slow
def def_fallback(game_state, team_id, my_player_id):
    ball = game_state.get("ball", {})
    ball_pos = ball.get("position", {"x": 0, "y": 0})
    players = game_state.get("players", [])
    my_goal_x, opp_goal_x = get_goal_positions(team_id)

    me = next((p for p in players
               if _player_idx(p) == my_player_id and _is_my_team(p, team_id)), None)
    if not me:
        return [{"commandType": "MOVE_TO", "playerId": my_player_id,
                 "parameters": {"target_x": my_goal_x * 0.5, "target_y": 0.0, "sprint": False}, "duration": 0}]

    pos = me.get("position", {"x": 0, "y": 0})
    d_ball = dist(pos, ball_pos)
    possession_id = _possession_idx(ball)
    ball_is_free = ball.get("isFree", True)

    i_have_ball = (
        (possession_id == my_player_id and d_ball < 10.0)
        or (d_ball < 3.0 and not ball_is_free)
        or (d_ball < 1.5)
    )

    if i_have_ball:
        teammates = [p for p in players
                     if _is_my_team(p, team_id) and _player_idx(p) in (2, 3, 4)]
        target_id = 3
        if teammates:
            opponents = [p for p in players if not _is_my_team(p, team_id)]
            def space(pl):
                pp = pl.get("position", {})
                if not opponents:
                    return 99.0
                return min(dist(pp, o.get("position", {})) for o in opponents)
            target_id = _player_idx(max(teammates, key=space))
        return [{"commandType": "PASS", "playerId": my_player_id,
                 "parameters": {"target_player_id": target_id, "type": "GROUND"}, "duration": 0}]

    ball_in_own_half = abs(ball_pos.get("x", 0) - my_goal_x) < abs(ball_pos.get("x", 0) - opp_goal_x)

    if d_ball < 12.0 and (ball_is_free or possession_id is None) and ball_in_own_half:
        return [{"commandType": "INTERCEPT", "playerId": my_player_id,
                 "parameters": {"aggressive": True}, "duration": 2}]

    if not ball_is_free and possession_id is not None and d_ball < 15.0 and ball_in_own_half:
        return [{"commandType": "PRESS_BALL", "playerId": my_player_id,
                 "parameters": {"intensity": 0.8}, "duration": 2}]

    target_x = my_goal_x * 0.5
    target_y = max(-14.0, min(14.0, ball_pos.get("y", 0) * 0.4))
    if my_goal_x < 0:
        target_x = max(my_goal_x, min(0.0, target_x))
    else:
        target_x = min(my_goal_x, max(0.0, target_x))
    return [{"commandType": "MOVE_TO", "playerId": my_player_id,
             "parameters": {"target_x": target_x, "target_y": target_y, "sprint": False}, "duration": 0}]


agent = create_agent(SYSTEM_PROMPT, model_id="us.amazon.nova-micro-v1:0")
create_invoke_handler(
    app, agent, MY_PLAYER_ID, POSITION_LABEL, def_fallback,
    fallback_cfg=DEF_CONFIG,
)

if __name__ == "__main__":
    app.run()
