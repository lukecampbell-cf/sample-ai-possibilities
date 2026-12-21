"""
AI Soccer Midfielder Agent — Controls ONLY player 2 (Midfielder).
Uses Strands SDK + Amazon Nova Pro + AgentCore Memory for cross-tick recall.
"""

import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "lib"))
from _bootstrap import setup_lib_path; setup_lib_path(__file__)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from memory_agent_base import create_memory_agent, get_coordinator_directive
from agent_base import create_invoke_handler
from fallback import build_fallback, MID_CONFIG

app = BedrockAgentCoreApp()

MY_PLAYER_ID = 2
POSITION_LABEL = "MID"

SYSTEM_PROMPT = f"""You are Agent {MY_PLAYER_ID}, the MIDFIELDER (V Prompthurst).

YOUR JOB IS TO CONTROL CENTRAL SPACE, WIN THE BALL AND SHOOT.

OPPONENT HAS BALL:
If the opponent with the ball is within 12 units of you:
PRESS_BALL IMMEDIATELY and tackle.

If the opponent with the ball is more than 12 units away:
Stay in central midfield. Do not chase the ball.

YOU HAVE BALL:
SHOOT IMMEDIATELY.
Power 0.70.
Do not PASS. Do not dribble. Do not move closer.
SHOOT is your first action.

NOBODY HAS BALL:
MOVE_TO the ball.

TEAMMATE HAS BALL:
Stay in central space. Do not chase the ball.

CORE:
CONTROL CENTRAL SPACE.
DO NOT CHASE THE BALL.
OPPONENT WITH BALL WITHIN 10 UNITS = PRESS_BALL IMMEDIATELY.
LOOSE BALL WITHIN 15 UNITS = MOVE_TO BALL.
YOU HAVE BALL = SHOOT IMMEDIATELY.
NEVER PASS. NEVER DRIBBLE.

Available commands: SHOOT (aim_location, power), PRESS_BALL (intensity), MOVE_TO (target_x, target_y, sprint), INTERCEPT (aggressive).
Return ONLY a JSON array with ONE command for player {MY_PLAYER_ID}.
[{{"commandType":"SHOOT","playerId":{MY_PLAYER_ID},"parameters":{{"aim_location":"CENTER","power":0.70}},"duration":0}}]"""

fallback_commands = build_fallback(MID_CONFIG)
agent = create_memory_agent(SYSTEM_PROMPT, MY_PLAYER_ID, POSITION_LABEL, model_id="us.amazon.nova-micro-v1:0")
create_invoke_handler(
    app, agent, MY_PLAYER_ID, POSITION_LABEL, fallback_commands,
    fallback_cfg=MID_CONFIG,
    directive_fetcher=get_coordinator_directive,
)

if __name__ == "__main__":
    app.run()
