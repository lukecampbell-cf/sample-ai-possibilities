"""
AI Soccer Goalkeeper Agent — Controls player 0.
Pure deterministic logic for guaranteed <100ms response time.
"""

import json
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "lib"))
from _bootstrap import setup_lib_path; setup_lib_path(__file__)

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from state import get_goal_positions, dist, _player_idx, _is_my_team, _possession_idx

app = BedrockAgentCoreApp()

MY_PLAYER_ID = 0
POSITION_LABEL = "GK"


def _cmd(cmd_type, params, duration=0):
    return {"commandType": cmd_type, "playerId": MY_PLAYER_ID,
            "parameters": params, "duration": duration}


def decide(game_state, team_id, my_player_id):
    ball = game_state.get("ball", {})
    ball_pos = ball.get("position", {"x": 0, "y": 0})
    players = game_state.get("players", [])
    my_goal_x, opp_goal_x = get_goal_positions(team_id)

    me = next((p for p in players
               if _player_idx(p) == my_player_id and _is_my_team(p, team_id)), None)
    if not me:
        return [_cmd("MOVE_TO", {"target_x": my_goal_x * 0.9, "target_y": 0.0, "sprint": False})]

    pos = me.get("position", {"x": 0, "y": 0})
    d_ball = dist(pos, ball_pos)
    possession_id = _possession_idx(ball)
    ball_is_free = ball.get("isFree", True)

    # Possession: generous detection
    i_have_ball = (
        (possession_id == my_player_id and d_ball < 10.0)
        or (d_ball < 3.0 and not ball_is_free)
        or (d_ball < 1.5)
    )

    # 1. Have ball → distribute to MID, FWD1 or FWD2 (whoever is most free)
    if i_have_ball:
        teammates = [p for p in players
                     if _is_my_team(p, team_id) and _player_idx(p) in (2, 3, 4)]
        if not teammates:
            teammates = [p for p in players
                         if _is_my_team(p, team_id) and _player_idx(p) != my_player_id]
        target_id = 3
        if teammates:
            opponents = [p for p in players if not _is_my_team(p, team_id)]
            def space(pl):
                pp = pl.get("position", {})
                if not opponents:
                    return 99.0
                return min(dist(pp, o.get("position", {})) for o in opponents)
            target_id = _player_idx(max(teammates, key=space))
        return [_cmd("GK_DISTRIBUTE", {"target_player_id": target_id, "method": "KICK"})]

    # 2. Ball loose and close → intercept only if ball is inside our box area
    ball_in_box_x = abs(ball_pos.get("x", 0) - my_goal_x) < 20.0
    ball_in_box_y = abs(ball_pos.get("y", 0)) < 18.0
    if d_ball < 12.0 and (ball_is_free or possession_id is None) and ball_in_box_x and ball_in_box_y:
        return [_cmd("INTERCEPT", {"aggressive": True}, duration=2)]

    # 3. Position between ball and goal — strictly inside own penalty box
    target_x = my_goal_x * 0.9
    target_y = max(-15.0, min(15.0, ball_pos.get("y", 0) * 0.4))
    # Clamp x: never leave the box (within 17 units of goal)
    box_limit = my_goal_x * 0.69
    if my_goal_x < 0:
        target_x = max(my_goal_x, min(box_limit, target_x))
    else:
        target_x = min(my_goal_x, max(box_limit, target_x))
    # Clamp y: stay within penalty box width (±15)
    target_y = max(-15.0, min(15.0, target_y))
    return [_cmd("MOVE_TO", {"target_x": target_x, "target_y": target_y, "sprint": False})]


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
        yield json.dumps([_cmd("MOVE_TO", {"target_x": -50.0, "target_y": 0.0, "sprint": False})])


if __name__ == "__main__":
    app.run()
