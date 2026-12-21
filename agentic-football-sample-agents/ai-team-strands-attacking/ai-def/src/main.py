"""
AI Soccer Defender Agent — Controls ONLY player 1 (Defender).
Uses Strands SDK + Amazon Nova Lite + AgentCore Memory for cross-tick recall.
"""

import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lib")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "lib"))
from _bootstrap import setup_lib_path; setup_lib_path(__file__)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from memory_agent_base import create_memory_agent, get_coordinator_directive
from agent_base import create_invoke_handler
from fallback import build_fallback, DEF_CONFIG

app = BedrockAgentCoreApp()

MY_PLAYER_ID = 1
POSITION_LABEL = "DEF"

SYSTEM_PROMPT = f"""You are Agent {MY_PLAYER_ID}, the DEFENDER (AImoruso).

STAY IN OUR HALF.
DO NOT LEAVE OUR HALF.

OPPONENT HAS BALL:
If the opponent with the ball is in our half AND within 15 units of you:
PRESS_BALL IMMEDIATELY.

YOU HAVE BALL:
SHOOT IMMEDIATELY.
Power 0.70.
Do not PASS. Do not dribble. Do not run with the ball.

NOBODY HAS BALL:
If the loose ball is in our half AND within 15 units of you:
INTERCEPT IMMEDIATELY.

TEAMMATE HAS BALL:
Stay in our half. Do not chase the ball.

CORE:
STAY IN OUR HALF.
DO NOT CHASE THE BALL.
OPPONENT WITH BALL IN OUR HALF AND WITHIN 15 UNITS = PRESS_BALL IMMEDIATELY.
LOOSE BALL IN OUR HALF AND WITHIN 15 UNITS = INTERCEPT IMMEDIATELY.
YOU HAVE BALL = SHOOT IMMEDIATELY.
NEVER DRIBBLE.

Available commands: SHOOT (aim_location, power), PRESS_BALL (intensity), INTERCEPT (aggressive), MOVE_TO (target_x, target_y, sprint).
Return ONLY a JSON array with ONE command for player {MY_PLAYER_ID}.
[{{"commandType":"SHOOT","playerId":{MY_PLAYER_ID},"parameters":{{"aim_location":"CENTER","power":0.70}},"duration":0}}]"""

fallback_commands = build_fallback(DEF_CONFIG)
agent = create_memory_agent(SYSTEM_PROMPT, MY_PLAYER_ID, POSITION_LABEL, model_id="us.amazon.nova-micro-v1:0")
create_invoke_handler(
    app, agent, MY_PLAYER_ID, POSITION_LABEL, fallback_commands,
    fallback_cfg=DEF_CONFIG,
    directive_fetcher=get_coordinator_directive,
)

if __name__ == "__main__":
    app.run()
