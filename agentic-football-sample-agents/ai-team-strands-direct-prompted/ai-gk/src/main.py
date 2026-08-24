"""
AI Soccer Goalkeeper Agent — Controls player 0.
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
from fallback import GK_CONFIG
from state import get_goal_positions, dist, _player_idx, _is_my_team, _possession_idx

app = BedrockAgentCoreApp()

MY_PLAYER_ID = 0
POSITION_LABEL = "GK"

SYSTEM_PROMPT = f"""You control player {MY_PLAYER_ID} (GK) in 5v5 soccer. Return ONE JSON command per tick.

STRICT RULES:
- You MUST stay on your goal line. Your x-position should always be within 2 units of your goal x-coordinate.
- Only move laterally (y-axis) to track the ball — slide along the line between the posts (y ±9 max).
- When hasBall=True OR distBall < 3: use GK_DISTRIBUTE to player 2, 3, or 4 (pick whoever is furthest from opponents), method KICK
- When ball is loose very close (distBall < 5): INTERCEPT aggressive true
- Otherwise: MOVE_TO on your goal line, shifting y toward the ball, sprint false
- NEVER use PASS or SHOOT. NEVER come off your line.

Commands:
- GK_DISTRIBUTE: target_player_id (int), method ("KICK")
- INTERCEPT: aggressive (bool)
- MOVE_TO: target_x (float), target_y (float), sprint (bool)

Format: [{{"commandType":"GK_DISTRIBUTE","playerId":0,"parameters":{{"target_player_id":3,"method":"KICK"}},"duration":0}}]"""


# Deterministic fallback — used when LLM fails or is too slow
def gk_fallback(game_state, team_id, my_player_id):
    ball = game_state.get("ball", {})
    ball_pos = ball.get("position", {"x": 0, "y": 0})
    players = game_state.get("players", [])
    my_goal_x, opp_goal_x = get_goal_positions(team_id)

    me = next((p for p in players
               if _player_idx(p) == my_player_id and _is_my_team(p, team_id)), None)
    if not me:
        return [{"commandType": "MOVE_TO", "playerId": my_player_id,
                 "parameters": {"target_x": my_goal_x * 0.9, "target_y": 0.0, "sprint": False}, "duration": 0}]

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
        return [{"commandType": "GK_DISTRIBUTE", "playerId": my_player_id,
                 "parameters": {"target_player_id": target_id, "method": "KICK"}, "duration": 0}]

    ball_in_box_x = abs(ball_pos.get("x", 0) - my_goal_x) < 20.0
    ball_in_box_y = abs(ball_pos.get("y", 0)) < 18.0
    if d_ball < 5.0 and (ball_is_free or possession_id is None) and ball_in_box_x and ball_in_box_y:
        return [{"commandType": "INTERCEPT", "playerId": my_player_id,
                 "parameters": {"aggressive": True}, "duration": 2}]

    # Stay on the goal line, slide laterally to track ball
    target_x = my_goal_x * 0.98  # virtually on the line
    target_y = max(-9.0, min(9.0, ball_pos.get("y", 0) * 0.5))
    return [{"commandType": "MOVE_TO", "playerId": my_player_id,
             "parameters": {"target_x": target_x, "target_y": target_y, "sprint": False}, "duration": 0}]


agent = create_agent(SYSTEM_PROMPT, model_id="us.amazon.nova-micro-v1:0")
create_invoke_handler(
    app, agent, MY_PLAYER_ID, POSITION_LABEL, gk_fallback,
    fallback_cfg=GK_CONFIG,
)

if __name__ == "__main__":
    app.run()
