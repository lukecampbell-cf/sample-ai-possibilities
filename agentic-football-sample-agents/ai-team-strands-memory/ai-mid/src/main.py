"""
AI Soccer Midfielder Agent — Controls player 2.
Deterministic logic with async background LLM tactical advisor.
Per-tick response stays <100ms. LLM updates tactics every 10 ticks in background.
"""

import json
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "lib"))
from _bootstrap import setup_lib_path; setup_lib_path(__file__)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from state import get_goal_positions, dist, _player_idx, _is_my_team, _possession_idx
from tactical_advisor import TacticalAdvisor

app = BedrockAgentCoreApp()

MY_PLAYER_ID = 2
POSITION_LABEL = "MID"

# Background LLM advisor — checks every 10 ticks, zero per-tick cost
advisor = TacticalAdvisor(position_label="MID", check_every=10)


def _cmd(cmd_type, params, duration=0):
    return {"commandType": cmd_type, "playerId": MY_PLAYER_ID,
            "parameters": params, "duration": duration}


def decide(game_state, team_id, my_player_id):
    # Get cached tactics (instant — no LLM wait)
    tactics = advisor.get_tactics(game_state, team_id, my_player_id)
    press_range = tactics.get("press_range", 12.0)
    press_intensity = tactics.get("press_intensity", 0.7)
    power_bias = tactics.get("shoot_power_bias", 0.0)
    y_bias = tactics.get("target_y_bias", 0.0)
    preferred_target = tactics.get("preferred_target")
    priority = tactics.get("priority", "default")

    ball = game_state.get("ball", {})
    ball_pos = ball.get("position", {"x": 0, "y": 0})
    players = game_state.get("players", [])
    my_goal_x, opp_goal_x = get_goal_positions(team_id)

    me = next((p for p in players
               if _player_idx(p) == my_player_id and _is_my_team(p, team_id)), None)
    if not me:
        return [_cmd("MOVE_TO", {"target_x": 0.0, "target_y": y_bias, "sprint": False})]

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

    # 1. Have ball in shooting range → shoot (unless coach says "pass")
    if i_have_ball and dist_to_opp_goal < 60.0 and priority != "pass":
        if dist_to_opp_goal > 55.0:
            power = 0.8 + power_bias
        else:
            power = 0.3 + 0.5 * (dist_to_opp_goal / 55.0) + power_bias
        power = max(0.1, min(1.0, round(power, 2)))
        return [_cmd("SHOOT", {"aim_location": "CENTER", "power": power})]

    # 2. Have ball → pass to forward with most space (or coach-preferred target)
    if i_have_ball:
        if preferred_target and preferred_target in (3, 4):
            target_id = preferred_target
        else:
            teammates = [p for p in players
                         if _is_my_team(p, team_id) and _player_idx(p) in (3, 4)]
            target_id = 3
            if teammates:
                opponents = [p for p in players if not _is_my_team(p, team_id)]
                def space(pl):
                    pp = pl.get("position", {})
                    if not opponents:
                        return 99.0
                    return min(dist(pp, o.get("position", {})) for o in opponents)
                target_id = _player_idx(max(teammates, key=space))
        return [_cmd("PASS", {"target_player_id": target_id, "type": "THROUGH"})]

    # 3. Ball loose and close → intercept
    if d_ball < 10.0 and (ball_is_free or possession_id is None):
        return [_cmd("INTERCEPT", {"aggressive": True}, duration=2)]

    # 4. Opponent has ball within press range → press
    #    But only if FWD1 and FWD2 aren't already closer to the ball (avoid doubling up)
    if not ball_is_free and possession_id is not None and d_ball < press_range:
        fwd1 = next((p for p in players if _player_idx(p) == 3 and _is_my_team(p, team_id)), None)
        fwd2 = next((p for p in players if _player_idx(p) == 4 and _is_my_team(p, team_id)), None)
        fwd1_closer = fwd1 and dist(fwd1.get("position", {}), ball_pos) < d_ball
        fwd2_closer = fwd2 and dist(fwd2.get("position", {}), ball_pos) < d_ball
        if not fwd1_closer and not fwd2_closer:
            return [_cmd("PRESS_BALL", {"intensity": press_intensity}, duration=2)]

    # 5. Position: centre of pitch, with tactical y-bias
    target_x = 0.0
    target_y = max(-15.0, min(15.0, ball_pos.get("y", 0) * 0.3 + y_bias))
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
        yield json.dumps([_cmd("MOVE_TO", {"target_x": 0.0, "target_y": 0.0, "sprint": False})])


if __name__ == "__main__":
    app.run()
