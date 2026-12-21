"""Memory-aware agent factory for AI soccer position agents.

Extends the shared lib's agent_base with AgentCoreMemorySessionManager
so each agent persists conversation history across game ticks.

Also provides:
  - `get_coordinator_directive()` — latest team-wide instruction from the coordinator
  - `resolve_possession()` — team-safe "who actually has the ball"
  - `validate_command()` — schema + possession legality check on model output
  - `burst_ok()` / `goal_side_of()` / `intercept_point()` / `clamp_target()` —
    movement helpers that keep the fallbacks emitting active one-shot commands
  - `create_memory_invoke_handler()` — entrypoint that fixes the team-blind
    hasBall flag in the shared state summary and discards illegal commands so
    the agent falls back to its deterministic tactics rather than emitting
    something the match server's realism checks reject.
"""

import asyncio
import json
import threading
import os
import re
import logging
from strands import Agent
from strands.models import BedrockModel
from bedrock_agentcore.memory import MemoryClient
from bedrock_agentcore.memory.integrations.strands.session_manager import AgentCoreMemorySessionManager
from bedrock_agentcore.memory.integrations.strands.config import AgentCoreMemoryConfig

from state import summarize_state, dist, _player_idx, _is_my_team, _possession_idx
from fallback import build_last_resort

_logger = logging.getLogger(__name__)


def create_memory_agent(
    system_prompt: str,
    player_id: int,
    position_label: str,
    model_id: str = "us.amazon.nova-micro-v1:0",
) -> Agent:
    """Create a Strands Agent backed by AgentCore Memory (STM).

    Required env vars:
      MEMORY_ID  — AgentCore Memory resource ID
      TEAM_ID    — used as actor_id and session_id prefix
    """
    memory_id = os.environ.get("MEMORY_ID")
    team_id = os.environ.get("TEAM_ID", "default-team")

    if not memory_id:
        raise RuntimeError("MEMORY_ID environment variable is required")

    session_manager = AgentCoreMemorySessionManager(
        agentcore_memory_config=AgentCoreMemoryConfig(
            memory_id=memory_id,
            session_id=f"match-{team_id}-{position_label}",
            actor_id=f"{team_id}-{position_label}",
        ),
        region_name=os.environ.get("AWS_DEFAULT_REGION"),
    )

    model = BedrockModel(model_id=model_id)
    return Agent(
        model=model,
        system_prompt=system_prompt,
        session_manager=session_manager,
    )


def get_coordinator_directive(position_label: str) -> str | None:
    """Retrieve the latest team directive from the coordinator's memory session.

    Returns the position-specific instruction string for `position_label`,
    or None if no directive has been stored yet.

    This reads the most recent event from the coordinator's shared session
    in AgentCore Memory and extracts the instruction for the given position.
    """
    memory_id = os.environ.get("MEMORY_ID")
    team_id = os.environ.get("TEAM_ID", "default-team")
    region = os.environ.get("AWS_DEFAULT_REGION")

    if not memory_id:
        return None

    try:
        client = MemoryClient(region_name=region)
        events = client.list_events(
            memory_id=memory_id,
            session_id=f"match-{team_id}-COORDINATOR",
            max_results=1,
        )

        if not events:
            return None

        latest_event = events[0]
        event_data = latest_event.get("event_data") or latest_event.get("eventData", {})
        directive_str = event_data.get("directive", "")

        if not directive_str:
            return None

        directive = json.loads(directive_str) if isinstance(directive_str, str) else directive_str

        # Extract position-specific instruction
        team_directive = directive.get("team_directive", "")
        positions = directive.get("positions", {})
        position_instruction = positions.get(position_label, "")

        if position_instruction:
            return f"[COORDINATOR] Team strategy: {team_directive} | Your instruction: {position_instruction}"
        elif team_directive:
            return f"[COORDINATOR] Team strategy: {team_directive}"
        else:
            return None

    except Exception as e:
        _logger.debug(f"Could not fetch coordinator directive: {e}")
        return None


# ---------------------------------------------------------------------------
# Command guard
#
# The match server runs realism checks on what an agent returns (e.g. "the GK
# must use GK_DISTRIBUTE while in possession", "PASS needs a target_player_id",
# "parameters must not be empty"). Small models drift, so rather than trusting
# raw LLM output we validate it here. Anything malformed or tactically illegal
# is dropped, which makes create_memory_invoke_handler() fall through to the agent's
# deterministic fallback — already known-good for that role.
# ---------------------------------------------------------------------------

REQUIRED_PARAMS = {
    "MOVE_TO": ("target_x", "target_y"),
    "PASS": ("target_player_id", "type"),
    "SHOOT": ("aim_location", "power"),
    "SLIDE_TACKLE": ("target_player_id",),
    "GK_DISTRIBUTE": ("target_player_id", "method"),
    "PRESS_BALL": ("intensity",),
    "MARK": ("target_player_id", "tightness"),
    "INTERCEPT": ("aggressive",),
    "FOLLOW_PLAYER": ("target_player_id", "target_team", "distance"),
    "SET_STANCE": ("stance",),
}

# Commands only legal while holding the ball, and only legal while not holding it.
ON_BALL_ONLY = {"PASS", "SHOOT", "GK_DISTRIBUTE"}
OFF_BALL_ONLY = {"INTERCEPT", "PRESS_BALL", "MARK", "FOLLOW_PLAYER", "SLIDE_TACKLE"}

ENUM_VALUES = {
    "type": {"GROUND", "AERIAL", "THROUGH"},
    "aim_location": {"TL", "TR", "BL", "BR", "CENTER"},
    "method": {"THROW", "KICK"},
    "tightness": {"LOOSE", "TIGHT"},
    "target_team": {"HOME", "AWAY"},
}

_NUMERIC_BOUNDS = {
    "target_x": (-55.0, 55.0),
    "target_y": (-35.0, 35.0),
    "power": (0.0, 1.0),
    "intensity": (0.0, 1.0),
    "distance": (0.0, 30.0),
}

_HAS_BALL_RE = re.compile(r"hasBall\s*=\s*(true|false)", re.IGNORECASE)

# The match server invokes each agent about every 2s and hard-times-out at 5s;
# a tick with no answer counts as inactive and the player holds its last command.
# We give the model less than that and answer from the tactical fallback if it
# has not replied, so every single tick returns a live command.
DECISION_DEADLINE = float(os.environ.get("DECISION_DEADLINE_SECONDS", "3.0"))


def _extract_json(text: str):
    """Pull the first JSON array (or object) out of an LLM response."""
    for pattern in (r"\[[\s\S]*\]", r"\{[\s\S]*\}"):
        match = re.search(pattern, text or "")
        if not match:
            continue
        try:
            parsed = json.loads(match.group())
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(parsed, dict):
            return [parsed]
        if isinstance(parsed, list):
            return parsed
    return None


def _coerce_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _coerce_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return None


def validate_command(
    cmd,
    my_player_id: int,
    has_ball=None,
    pass_targets=None,
    forced_params=None,
    on_ball_command=None,
    me=None,
):
    """Return a cleaned command dict, or None if it must be discarded.

    has_ball        — True/False/None (unknown); gates on-ball vs off-ball commands
    pass_targets    — allowed target_player_id values for PASS / GK_DISTRIBUTE
    forced_params   — {commandType: {param: value}} overrides (e.g. GK method=KICK)
    on_ball_command — if set, the ONLY command allowed while holding the ball
    me              — our player dict; used to reject a maintained command the
                      player is already performing (a repeat is not an active tick)
    """
    if not isinstance(cmd, dict):
        return None

    ctype = cmd.get("commandType")
    if not isinstance(ctype, str):
        return None
    ctype = ctype.strip().upper()
    if ctype not in REQUIRED_PARAMS:          # also rejects CLEAR_OVERRIDE / RESET
        return None

    params = cmd.get("parameters")
    if not isinstance(params, dict) or not params:
        return None
    params = dict(params)

    for param, value in (forced_params or {}).get(ctype, {}).items():
        params[param] = value

    # possession legality
    if has_ball is True:
        if ctype in OFF_BALL_ONLY:
            return None
        # MOVE_TO while carrying the ball is fine; other on-ball commands must
        # match the role's required action (e.g. the GK must GK_DISTRIBUTE).
        if on_ball_command and ctype in ON_BALL_ONLY and ctype != on_ball_command:
            return None
    if has_ball is False and ctype in ON_BALL_ONLY:
        return None

    # Re-asserting a maintained command the player is already performing gives
    # the server nothing new to apply, and enough of those fail the activity
    # check. Drop it and let the fallback produce a real action instead.
    if me is not None and ctype in MAINTAINED_COMMANDS and not burst_ok(me, ctype):
        return None

    # required params present
    for param in REQUIRED_PARAMS[ctype]:
        if params.get(param) is None:
            return None

    # enums
    for param, allowed in ENUM_VALUES.items():
        if param in params:
            value = params[param]
            if not isinstance(value, str) or value.strip().upper() not in allowed:
                return None
            params[param] = value.strip().upper()

    # numbers, clamped to legal ranges
    for param, (lo, hi) in _NUMERIC_BOUNDS.items():
        if param in params:
            number = _coerce_number(params[param])
            if number is None:
                return None
            params[param] = max(lo, min(hi, number))

    if "aggressive" in params:
        flag = _coerce_bool(params["aggressive"])
        if flag is None:
            return None
        params["aggressive"] = flag

    if "stance" in params:
        stance = _coerce_number(params["stance"])
        if stance is None or int(stance) not in (0, 1, 2):
            return None
        params["stance"] = int(stance)

    if "target_player_id" in params:
        target = _coerce_number(params["target_player_id"])
        if target is None:
            return None
        target = int(target)
        if ctype == "SLIDE_TACKLE" and target == -1:
            pass                              # -1 means "the ball carrier"
        elif not 0 <= target <= 4:
            return None
        if ctype in ("PASS", "GK_DISTRIBUTE"):
            if target == my_player_id:
                return None                   # no passing to yourself
            if pass_targets and target not in pass_targets:
                return None
        params["target_player_id"] = target

    duration = cmd.get("duration", 0)
    duration = _coerce_number(duration)
    duration = 0 if duration is None else int(duration)

    return {
        "commandType": ctype,
        "playerId": my_player_id,
        "parameters": params,
        "duration": duration,
    }


HOLD_RADIUS = 10.0   # a nominal holder further than this from the ball doesn't really have it


def resolve_possession(ball, players, team_id):
    """(holder_index, we_have_it) — team-safe possession resolution.

    Two quirks of the payload are handled here:
      1. The server reuses agentId_0..agentId_4 for BOTH teams, so the index
         alone is ambiguous — whichever candidate is nearest the ball wins.
         The shared lib's get_possession_info() does NOT do this, which is why
         summarize_state() can report hasBall=True when the opponent's
         same-numbered player is the one actually holding it.
      2. possessionAgentId and isFree can disagree. Geometry decides: if the
         nominal holder is not within HOLD_RADIUS of the ball, the ball is loose.
    """
    idx = _possession_idx(ball)
    if idx is None:
        return None, False
    ball_pos = ball.get("position", {})
    candidates = [p for p in players if _player_idx(p) == idx]
    if not candidates:
        return None, False
    holder = min(candidates, key=lambda p: dist(p.get("position", {}), ball_pos))
    if dist(holder.get("position", {}), ball_pos) > HOLD_RADIUS:
        return None, False
    return idx, _is_my_team(holder, team_id)


# ---------------------------------------------------------------------------
# Movement helpers shared by the position fallbacks
#
# The match server counts a tick as ACTIVE when the agent gives the player
# something new to do. Re-asserting a maintained command (MARK / PRESS_BALL /
# INTERCEPT / FOLLOW_PLAYER) tick after tick reads as holding rather than
# acting — a defender returning MARK five ticks running scores 0/5 and fails
# the check. So the fallbacks express marking and pressing as MOVE_TO with
# fresh coordinates, and keep the maintained commands for close-range bursts
# that are not already in progress.
# ---------------------------------------------------------------------------

MAINTAINED_COMMANDS = {"PRESS_BALL", "MARK", "INTERCEPT", "FOLLOW_PLAYER"}

_LAST_ACTION_HINTS = {
    "PRESS_BALL": ("press",),
    "INTERCEPT": ("intercept",),
    "MARK": ("mark",),
    "FOLLOW_PLAYER": ("follow",),
}


def burst_ok(me: dict, command_type: str) -> bool:
    """True if this maintained command would be a NEW action for the player.

    Reads lastAction from the payload; if the player is already doing this,
    the caller should move instead of re-issuing it.
    """
    hints = _LAST_ACTION_HINTS.get(command_type)
    if not hints:
        return True
    last = str(me.get("lastAction", "")).lower()
    return not any(hint in last for hint in hints)


def clamp_target(x, y):
    """Keep a MOVE_TO target inside the pitch."""
    return max(-54.0, min(54.0, float(x))), max(-34.0, min(34.0, float(y)))


def goal_side_of(target_pos: dict, goal_x: float, standoff: float = 3.5):
    """A point just goal-side of a target — where you stand to close them down."""
    tx = float(target_pos.get("x", 0.0))
    ty = float(target_pos.get("y", 0.0))
    step = -standoff if goal_x < tx else standoff
    return tx + step, ty


def intercept_point(ball_pos: dict, ball_vel: dict, lead: float = 1.5):
    """Where the ball is heading — run at that, not at where it currently is."""
    return (float(ball_pos.get("x", 0.0)) + float(ball_vel.get("x", 0.0)) * lead,
            float(ball_pos.get("y", 0.0)) + float(ball_vel.get("y", 0.0)) * lead)


def create_memory_invoke_handler(
    app,
    agent,
    my_player_id: int,
    position_label: str,
    fallback_fn,
    fallback_cfg,
    directive_fetcher=None,
    pass_targets=None,
    forced_params=None,
    on_ball_command=None,
):
    """Register the @app.entrypoint handler for a memory agent.

    Same three-layer shape as the shared lib's create_invoke_handler (LLM →
    rule-based fallback → last resort), plus two corrections that matter for the
    match server's realism checks:

      1. The hasBall flag in the state summary is recomputed team-safely, so the
         model is never told it has the ball when an opponent is holding it.
      2. Every command the model returns is validated against the real game
         state. Anything malformed or illegal for the current possession is
         discarded and the deterministic fallback runs instead.
    """
    log = app.logger
    last_resort = build_last_resort(fallback_cfg, my_player_id)

    # A model call that blew the deadline keeps running in its thread. This lock
    # stops the next tick from invoking the same Agent concurrently (Strands
    # Agents hold mutable conversation state and are not thread-safe) — that
    # tick just uses the fallback instead.
    model_lock = threading.Lock()

    def call_model(text):
        if not model_lock.acquire(blocking=False):
            return ""          # previous tick's call still in flight
        try:
            return str(agent(text))
        finally:
            model_lock.release()

    @app.entrypoint
    async def invoke(payload, context):
        try:
            prompt = payload.get("prompt", "{}")
            prompt_data = json.loads(prompt) if isinstance(prompt, str) else prompt

            game_state = prompt_data.get("gameState", {})
            team_id = prompt_data.get("teamId", 0)
            my_players = prompt_data.get("myPlayers", [my_player_id])
            effective_pid = my_players[0] if my_players else my_player_id

            players = game_state.get("players", [])
            ball = game_state.get("ball", {})
            holder_id, we_have_ball = resolve_possession(ball, players, team_id)
            
            # Also check the raw possessionAgentId from the ball payload
            raw_holder = ball.get("possessionAgentId") or ball.get("possession_agent_id")
            raw_holder_id = None
            if raw_holder is not None:
                try:
                    raw_holder_id = int(str(raw_holder).replace("agentId_", ""))
                except (ValueError, TypeError):
                    pass

            me = next((p for p in players
                       if _player_idx(p) == effective_pid and _is_my_team(p, team_id)), None)
            me_pos = me.get("position", {}) if me else {}
            ball_pos = ball.get("position", {})
            d_ball = dist(me_pos, ball_pos) if me else 99.0

            has_ball = bool(
                (we_have_ball and holder_id == effective_pid)
                or (raw_holder_id == effective_pid and d_ball < 10.0)
                or (d_ball < 3.0 and not ball.get("isFree", False))
            )

            summary = summarize_state(game_state, team_id, effective_pid, position_label)
            # Correct the shared summariser's team-blind hasBall flag.
            summary = _HAS_BALL_RE.sub(f"hasBall={has_ball}", summary, count=1)

            if directive_fetcher:
                try:
                    directive = directive_fetcher(position_label)
                    if directive:
                        summary = f"{directive}\n\n{summary}"
                        log.info(f"{position_label} applying coordinator directive")
                except Exception as df_err:
                    log.debug(f"Directive fetch skipped: {df_err}")

            log.info(
                f"{position_label} agent invoked for team {team_id}, "
                f"player {effective_pid}, hasBall={has_ball}"
            )

            try:
                response_text = await asyncio.wait_for(
                    asyncio.to_thread(call_model, summary), DECISION_DEADLINE
                )
            except asyncio.TimeoutError:
                log.warn(
                    f"{position_label} model exceeded {DECISION_DEADLINE}s — "
                    f"answering from the tactical fallback so the tick is not lost"
                )
                response_text = ""
            except Exception as model_err:
                log.warn(f"{position_label} model call failed ({model_err}) — using fallback")
                response_text = ""

            candidates = _extract_json(response_text)
            command = None
            if candidates:
                command = validate_command(
                    candidates[0], effective_pid,
                    has_ball=has_ball,
                    pass_targets=pass_targets,
                    forced_params=forced_params,
                    on_ball_command=on_ball_command,
                    me=me,
                )

            if command is not None:
                command["teamId"] = team_id
                log.info(f"{position_label} LLM command accepted: {command['commandType']}")
                yield json.dumps([command])
            else:
                reason = "unparseable" if not candidates else "rejected by guard"
                log.warn(
                    f"{position_label} LLM output {reason} "
                    f"({response_text[:160]!r}) — using tactical fallback"
                )
                yield json.dumps(fallback_fn(game_state, team_id, effective_pid))

        except Exception as e:
            log.error(f"{position_label} agent error: {e}")
            try:
                prompt_data = json.loads(payload.get("prompt", "{}"))
                team_id = prompt_data.get("teamId", 0)
                my_players = prompt_data.get("myPlayers", [my_player_id])
                effective_pid = my_players[0] if my_players else my_player_id
                yield json.dumps(
                    fallback_fn(prompt_data.get("gameState", {}), team_id, effective_pid)
                )
            except Exception:
                cmd = dict(last_resort)
                cmd["teamId"] = 0
                yield json.dumps([cmd])

    return invoke
