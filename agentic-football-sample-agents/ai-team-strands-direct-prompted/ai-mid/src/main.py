"""
AI Soccer Midfielder Agent — Controls player 2.
LLM-prompted with deterministic fallback for reliability.
Background tactical advisor still runs for coach instructions.
"""

import json
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "lib"))
from _bootstrap import setup_lib_path; setup_lib_path(__file__)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from agent_base import create_agent, create_invoke_handler
from fallback import MID_CONFIG
from state import get_goal_positions, dist, _player_idx, _is_my_team, _possession_idx
from tactical_advisor import TacticalAdvisor

app = BedrockAgentCoreApp()

MY_PLAYER_ID = 2
POSITION_LABEL = "MID"

advisor = TacticalAdvisor(position_label="MID", check_every=10)

SYSTEM_PROMPT = f"""You control player {MY_PLAYER_ID} (MID, box-to-box midfielder) in 5v5 soccer. Return ONE JSON command per tick.

ROLE: You are the engine of the team. You link defence and attack. You decide whether to shoot or distribute.

DECISION PRIORITIES (pick the FIRST that applies):
1. hasBall=True AND you are in the opponent half or within 5 units of halfway → SHOOT aim_location CENTER, power scaled by distance (0.8 far, 0.3 close to goal)
2. hasBall=True AND deeper in own half → PASS to player 3 or 4 (whichever has more space from opponents), type THROUGH
3. Ball loose within 10 units → INTERCEPT aggressive true
4. Opponent has ball within 12 units AND neither FWD1 nor FWD2 is closer to ball than you → PRESS_BALL intensity 0.7
5. Otherwise → MOVE_TO centre of pitch (x=0), tracking ball y slightly, sprint false

AWARENESS:
- Check FWD1 (player 3) and FWD2 (player 4) positions before pressing — don't double up if they're already closer
- Prefer passing to the forward who is furthest from any opponent
- When shooting, aim CENTER and reduce power the closer you are to goal (placement over power)

Commands:
- SHOOT: aim_location ("TL"|"TR"|"BL"|"BR"|"CENTER"), power (0.0-1.0)
- PASS: target_player_id (int), type ("GROUND"|"THROUGH")
- INTERCEPT: aggressive (bool)
- PRESS_BALL: intensity (0.0-1.0)
- MOVE_TO: target_x (float), target_y (float), sprint (bool)

NEVER use MARK or SET_STANCE.

Format: [{{"commandType":"SHOOT","playerId":2,"parameters":{{"aim_location":"CENTER","power":0.6}},"duration":0}}]"""


# Deterministic fallback — used when LLM fails or is too slow
def mid_fallback(game_state, team_id, my_player_id):
    tactics = advisor.get_tactics(game_state, team_id, my_player_id)
    press_range = tactics.get("press_range", 12.0)
    press_intensity = tactics.get("press_intensity", 0.7)
    power_bias = tactics.get("shoot_power_bias", 0.0)
    y_bias = tactics.get("target_y_bias", 0.0)

    ball = game_state.get("ball", {})
    ball_pos = ball.get("position", {"x": 0, "y": 0})
    players = game_state.get("players", [])
    my_goal_x, opp_goal_x = get_goal_positions(team_id)

    me = next((p for p in players
               if _player_idx(p) == my_player_id and _is_my_team(p, team_id)), None)
    if not me:
        return [{"commandType": "MOVE_TO", "playerId": my_player_id,
                 "parameters": {"target_x": 0.0, "target_y": y_bias, "sprint": False}, "duration": 0}]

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

    # 1. Shoot from opponent half or near halfway
    if i_have_ball and dist_to_opp_goal < 60.0:
        if dist_to_opp_goal > 55.0:
            power = 0.8 + power_bias
        else:
            power = 0.3 + 0.5 * (dist_to_opp_goal / 55.0) + power_bias
        power = max(0.1, min(1.0, round(power, 2)))
        return [{"commandType": "SHOOT", "playerId": my_player_id,
                 "parameters": {"aim_location": "CENTER", "power": power}, "duration": 0}]

    # 2. Pass to forward with most space
    if i_have_ball:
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
        return [{"commandType": "PASS", "playerId": my_player_id,
                 "parameters": {"target_player_id": target_id, "type": "THROUGH"}, "duration": 0}]

    # 3. Intercept
    if d_ball < 10.0 and (ball_is_free or possession_id is None):
        return [{"commandType": "INTERCEPT", "playerId": my_player_id,
                 "parameters": {"aggressive": True}, "duration": 2}]

    # 4. Press (only if FWD1/FWD2 aren't closer)
    if not ball_is_free and possession_id is not None and d_ball < press_range:
        fwd1 = next((p for p in players if _player_idx(p) == 3 and _is_my_team(p, team_id)), None)
        fwd2 = next((p for p in players if _player_idx(p) == 4 and _is_my_team(p, team_id)), None)
        fwd1_closer = fwd1 and dist(fwd1.get("position", {}), ball_pos) < d_ball
        fwd2_closer = fwd2 and dist(fwd2.get("position", {}), ball_pos) < d_ball
        if not fwd1_closer and not fwd2_closer:
            return [{"commandType": "PRESS_BALL", "playerId": my_player_id,
                     "parameters": {"intensity": press_intensity}, "duration": 2}]

    # 5. Hold centre
    target_y = max(-15.0, min(15.0, ball_pos.get("y", 0) * 0.3 + y_bias))
    return [{"commandType": "MOVE_TO", "playerId": my_player_id,
             "parameters": {"target_x": 0.0, "target_y": target_y, "sprint": False}, "duration": 0}]


agent = create_agent(SYSTEM_PROMPT, model_id="us.amazon.nova-micro-v1:0")
create_invoke_handler(
    app, agent, MY_PLAYER_ID, POSITION_LABEL, mid_fallback,
    fallback_cfg=MID_CONFIG,
)

if __name__ == "__main__":
    app.run()
