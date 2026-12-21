"""Command-guard + scrimmage suite for the memory team.

Feeds each agent deliberately bad model output (wrong method, illegal target,
empty parameters, prose, on-ball commands with no ball) and asserts the guard
drops it so the deterministic fallback runs. Ends with a 5-tick x 5-agent x
2-team sweep applying the same realism rules the match server checks.

    python3 check_guard.py
"""
import importlib.util, json, os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "lib")
if not os.path.isdir(LIB):
    LIB = os.path.join(HERE, "..", "lib")      # full-repo layout: agents/lib
sys.path.insert(0, LIB); sys.path.insert(0, HERE)

REPLY = {"text": "[]"}

def stub():
    rt = types.ModuleType("bedrock_agentcore.runtime")
    CAPTURED.clear()
    class FakeApp:
        class logger:
            info = warn = error = debug = staticmethod(lambda *a, **k: None)
        def entrypoint(self, fn): CAPTURED.append(fn); return fn
        def run(self): pass
    rt.BedrockAgentCoreApp = FakeApp
    mem = types.ModuleType("bedrock_agentcore.memory")
    class MemoryClient:
        def __init__(self, **kw): pass
        def list_events(self, **kw): return []
    mem.MemoryClient = MemoryClient
    class C:
        def __init__(self, **kw): pass
        def register_hooks(self, *a, **k): pass
    cfg = types.ModuleType("bedrock_agentcore.memory.integrations.strands.config"); cfg.AgentCoreMemoryConfig = C
    sm = types.ModuleType("bedrock_agentcore.memory.integrations.strands.session_manager"); sm.AgentCoreMemorySessionManager = C
    strands = types.ModuleType("strands")
    class ScriptedAgent:
        def __init__(self, **kw): pass
        def __call__(self, prompt, *a, **k):
            PROMPTS.append(prompt)
            if REPLY.get("sleep"):
                import time
                time.sleep(REPLY["sleep"])
            return REPLY["text"]
    strands.Agent = ScriptedAgent
    models = types.ModuleType("strands.models")
    class BedrockModel:
        def __init__(self, **kw): pass
    models.BedrockModel = BedrockModel
    sys.modules.update({
        "bedrock_agentcore": types.ModuleType("bedrock_agentcore"), "bedrock_agentcore.runtime": rt,
        "bedrock_agentcore.memory": mem,
        "bedrock_agentcore.memory.integrations": types.ModuleType("bedrock_agentcore.memory.integrations"),
        "bedrock_agentcore.memory.integrations.strands": types.ModuleType("bedrock_agentcore.memory.integrations.strands"),
        "bedrock_agentcore.memory.integrations.strands.config": cfg,
        "bedrock_agentcore.memory.integrations.strands.session_manager": sm,
        "strands": strands, "strands.models": models,
    })

CAPTURED = []
PROMPTS = []
os.environ["DECISION_DEADLINE_SECONDS"] = "0.4"   # keep the timeout test quick
stub()
os.environ["MEMORY_ID"] = "t"; os.environ["TEAM_ID"] = "0"
from test_helpers import GAME_STATE
from state import _player_idx as _pi
import copy, asyncio

def load(d):
    CAPTURED.clear(); sys.modules.pop("main", None)
    spec = importlib.util.spec_from_file_location("main", os.path.join(HERE, d, "src", "main.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m, CAPTURED[0]

def run(fn, gs, pid, team=0):
    payload = {"prompt": json.dumps({"gameState": gs, "teamId": team, "myPlayers": [pid]})}
    async def go():
        return [c async for c in fn(payload, None)]
    return json.loads(asyncio.run(go())[0])

def with_ball(pid, ball=(-48.0, 0.0), team="home"):
    gs = copy.deepcopy(GAME_STATE)
    gs["ball"]["position"] = {"x": ball[0], "y": ball[1], "z": 0}
    gs["ball"]["possessionAgentId"] = f"agentId_{pid}"
    gs["ball"]["isFree"] = False
    for pl in gs["players"]:
        if pl["agentId"] == f"agentId_{pid}":
            pl["position"] = dict(gs["ball"]["position"]) if pl["teamCode"] == team else {"x": ball[0], "y": ball[1] + 40}
    return gs

FAILS = []
def want(label, cmds, ctype=None, **params):
    c = cmds[0]
    if len(cmds) != 1: FAILS.append(f"{label}: {len(cmds)} commands")
    if ctype and c["commandType"] != ctype:
        FAILS.append(f"{label}: expected {ctype}, got {c['commandType']} {c['parameters']}"); return
    for k, v in params.items():
        if c["parameters"].get(k) != v:
            FAILS.append(f"{label}: {k}={c['parameters'].get(k)}, wanted {v}")
    print(f"  [{label}] {c['commandType']} {json.dumps(c['parameters'])}")

print("=== GK guard, holding the ball ===")
m, fn = load("ai-gk")
gs = with_ball(0)
for label, reply in [
    ("model says THROW",        '[{"commandType":"GK_DISTRIBUTE","playerId":0,"parameters":{"target_player_id":3,"method":"THROW"},"duration":0}]'),
    ("model kicks to DEF",      '[{"commandType":"GK_DISTRIBUTE","playerId":0,"parameters":{"target_player_id":1,"method":"KICK"},"duration":0}]'),
    ("model intercepts on ball",'[{"commandType":"INTERCEPT","playerId":0,"parameters":{"aggressive":true},"duration":3}]'),
    ("empty parameters",        '[{"commandType":"GK_DISTRIBUTE","playerId":0,"parameters":{},"duration":0}]'),
    ("no target_player_id",     '[{"commandType":"GK_DISTRIBUTE","playerId":0,"parameters":{"method":"KICK"},"duration":0}]'),
    ("prose, no JSON",          'I would kick it to the forward.'),
    ("valid kick to FWD1",      '[{"commandType":"GK_DISTRIBUTE","playerId":0,"parameters":{"target_player_id":3,"method":"KICK"},"duration":0}]'),
]:
    REPLY["text"] = reply
    want(label, run(fn, gs, 0), "GK_DISTRIBUTE", method="KICK")
    assert run(fn, gs, 0)[0]["parameters"]["target_player_id"] in (2, 3, 4), label

print("=== off-ball hallucinations get dropped ===")
for d, pid in [("ai-gk", 0), ("ai-def", 1), ("ai-mid", 2), ("ai-fwd1", 3), ("ai-fwd2", 4)]:
    m, fn = load(d)
    gs = with_ball(2)                       # midfielder has it, so nobody else does
    REPLY["text"] = '[{"commandType":"SHOOT","playerId":%d,"parameters":{"aim_location":"TR","power":0.9},"duration":0}]' % pid
    cmds = run(fn, gs, pid)
    if pid == 2:
        want(f"{d} shoots (legal, has ball)", cmds, "SHOOT")
    else:
        c = cmds[0]
        if c["commandType"] == "SHOOT":
            FAILS.append(f"{d}: allowed SHOOT without the ball")
        else:
            print(f"  [{d} SHOOT without ball -> dropped] {c['commandType']} {json.dumps(c['parameters'])}")

print("=== DEF must release, not shoot or dribble ===")
m, fn = load("ai-def")
gs = with_ball(1, ball=(-20.0, 8.0))
REPLY["text"] = '[{"commandType":"SHOOT","playerId":1,"parameters":{"aim_location":"TR","power":0.9},"duration":0}]'
cmds = run(fn, gs, 1); want("DEF told to shoot -> released instead", cmds, "PASS")
assert cmds[0]["parameters"]["target_player_id"] in (2, 3, 4)
REPLY["text"] = '[{"commandType":"PASS","playerId":1,"parameters":{"target_player_id":0,"type":"GROUND"},"duration":0}]'
cmds = run(fn, fn and gs, 1); want("DEF passes to GK -> rejected", cmds, "PASS")
assert cmds[0]["parameters"]["target_player_id"] != 0, "defender passed back to the keeper"

print("=== opponent's same-numbered player has the ball (the agentId collision) ===")
import re as _re
for d, pid in [("ai-gk", 0), ("ai-def", 1), ("ai-fwd1", 3)]:
    m, fn = load(d)
    # away player <pid> holds it deep in THEIR half; our same-numbered player is elsewhere
    gs = copy.deepcopy(GAME_STATE)
    ball = {"x": 46.0, "y": 2.0, "z": 0}
    gs["ball"].update({"position": ball, "possessionAgentId": f"agentId_{pid}", "isFree": False})
    for pl in gs["players"]:
        if pl["agentId"] == f"agentId_{pid}":
            pl["position"] = {"x": 46.0, "y": 2.0} if pl["teamCode"] == "away" else {"x": -30.0, "y": -6.0}
    PROMPTS.clear()
    REPLY["text"] = ('[{"commandType":"GK_DISTRIBUTE","playerId":0,"parameters":{"target_player_id":3,"method":"KICK"},"duration":0}]'
                     if d == "ai-gk" else
                     '[{"commandType":"PASS","playerId":%d,"parameters":{"target_player_id":2,"type":"GROUND"},"duration":0}]' % pid)
    cmds = run(fn, gs, pid)
    told = _re.search(r"hasBall=(\w+)", PROMPTS[0]).group(1)
    if told != "False":
        FAILS.append(f"{d}: model was told hasBall={told} while the OPPONENT held the ball")
    if cmds[0]["commandType"] in ("PASS", "SHOOT", "GK_DISTRIBUTE"):
        FAILS.append(f"{d}: emitted {cmds[0]['commandType']} with no ball (would fail realism checks)")
    else:
        print(f"  [{d}] told hasBall={told}, emitted {cmds[0]['commandType']} {json.dumps(cmds[0]['parameters'])}")

print("=== slow model must not cost us the tick ===")
ACTIVE_EXCLUDED = {"SET_STANCE", "CLEAR_OVERRIDE", "RESET"}
for d, pid in [("ai-gk", 0), ("ai-def", 1), ("ai-mid", 2), ("ai-fwd1", 3), ("ai-fwd2", 4)]:
    m, fn = load(d)
    gs = with_ball(pid, ball=(-48.0, 0.0) if pid == 0 else (12.0, -4.0))
    REPLY["text"] = "too late"
    REPLY["sleep"] = 1.2                       # 3x the test deadline
    cmds = run(fn, gs, pid)
    REPLY["sleep"] = 0
    c = cmds[0]
    if c["commandType"] in ACTIVE_EXCLUDED:
        FAILS.append(f"{d}: slow model produced a passive {c['commandType']}")
    elif d == "ai-gk" and c["commandType"] != "GK_DISTRIBUTE":
        FAILS.append(f"ai-gk: slow model + possession gave {c['commandType']}, not GK_DISTRIBUTE")
    else:
        print(f"  [{d} model timed out] still returned {c['commandType']} {json.dumps(c['parameters'])}")

print("=== model spamming a maintained command gets overridden ===")
for d, pid, spam in [("ai-def", 1, "MARK"), ("ai-fwd1", 3, "MARK"), ("ai-gk", 0, "INTERCEPT")]:
    m, fn = load(d)
    gs = copy.deepcopy(GAME_STATE)
    gs["ball"].update({"position": {"x": 8.0, "y": 3.0, "z": 0},
                       "velocity": {"x": -1.0, "y": 0.0, "z": 0},
                       "possessionAgentId": "agentId_2", "isFree": False})
    for pl in gs["players"]:
        if pl["agentId"] == "agentId_2":
            pl["position"] = {"x": 8.0, "y": 3.0} if pl["teamCode"] == "away" else {"x": -30.0, "y": -22.0}
        if pl["teamCode"] == "home" and _pi(pl) == pid:
            pl["lastAction"] = "CoachMark" if spam == "MARK" else "InterceptBallCarrier"
    REPLY["text"] = ('[{"commandType":"MARK","playerId":%d,"parameters":{"target_player_id":2,"tightness":"TIGHT"},"duration":3}]' % pid
                     if spam == "MARK" else
                     '[{"commandType":"INTERCEPT","playerId":%d,"parameters":{"aggressive":true},"duration":3}]' % pid)
    c = run(fn, gs, pid)[0]
    if c["commandType"] == spam:
        FAILS.append(f"{d}: repeated {spam} passed the guard (would read as an inactive tick)")
    else:
        print(f"  [{d} already {spam}ing, model says {spam} again] -> {c['commandType']} {json.dumps(c['parameters'])}")
REPLY["text"] = "model unavailable"

print("=== activity rate over consecutive ticks (the 0/5 failure mode) ===")
ONE_SHOT = {"MOVE_TO", "PASS", "SHOOT", "GK_DISTRIBUTE", "SLIDE_TACKLE"}
ACTION_NAME = {"MOVE_TO": "CoachMoveTo", "PRESS_BALL": "CoachPressBall",
               "INTERCEPT": "InterceptBallCarrier", "MARK": "CoachMark",
               "FOLLOW_PLAYER": "CoachFollowPlayer", "PASS": "PassTo",
               "SHOOT": "ShootAtGoal", "GK_DISTRIBUTE": "GkDistribute",
               "SET_STANCE": "SetStance"}
REPLY["text"] = "model unavailable"          # pure fallback, worst case
TICKS = 6
for d, pid in [("ai-gk", 0), ("ai-def", 1), ("ai-mid", 2), ("ai-fwd1", 3), ("ai-fwd2", 4)]:
    m, fn = load(d)
    # the scenario that scored 0/5: an opponent carries the ball, nowhere near us
    last_action = "CoachMoveTo"
    seq = []
    for tick in range(TICKS):
        gs = copy.deepcopy(GAME_STATE)
        bx = 24.0 - tick * 3.0
        gs["ball"].update({"position": {"x": bx, "y": 4.0, "z": 0},
                           "velocity": {"x": -2.0, "y": 0.0, "z": 0},
                           "possessionAgentId": "agentId_2", "isFree": False})
        for pl in gs["players"]:
            if pl["agentId"] == "agentId_2":
                pl["position"] = {"x": bx, "y": 4.0} if pl["teamCode"] == "away" else {"x": -34.0, "y": -20.0}
            if pl["teamCode"] == "home" and _pi(pl) == pid:
                pl["lastAction"] = last_action
        c = run(fn, gs, pid)[0]
        seq.append(c["commandType"])
        last_action = ACTION_NAME.get(c["commandType"], "Unknown")
    active = sum(1 for ct in seq if ct in ONE_SHOT)
    repeats = sum(1 for a, b in zip(seq, seq[1:]) if a == b and a not in ONE_SHOT)
    if active * 2 <= TICKS:
        FAILS.append(f"{d}: only {active}/{TICKS} one-shot commands ({seq})")
    elif repeats:
        FAILS.append(f"{d}: repeated a maintained command back-to-back ({seq})")
    else:
        print(f"  [{d}] {active}/{TICKS} one-shot: {' -> '.join(seq)}")

print("=== scrimmage realism sweep (5 ticks x 5 agents, garbage model) ===")
REPLY["text"] = "no."
ON_BALL = {"PASS", "SHOOT", "GK_DISTRIBUTE"}
OFF_BALL = {"INTERCEPT", "PRESS_BALL", "MARK", "FOLLOW_PLAYER", "SLIDE_TACKLE"}
ticks = [
    ("kickoff, ball centre free", None, (0.0, 0.0)),
    ("we build from the back",    0,    (-48.0, 0.0)),
    ("defender wins it",          1,    (-22.0, 6.0)),
    ("mid drives forward",        2,    (10.0, -2.0)),
    ("striker in the box",        3,    (44.0, -6.0)),
]
for d, pid in [("ai-gk", 0), ("ai-def", 1), ("ai-mid", 2), ("ai-fwd1", 3), ("ai-fwd2", 4)]:
    m, fn = load(d)
    for label, holder, ball in ticks:
        gs = with_ball(holder, ball=ball) if holder is not None else copy.deepcopy(GAME_STATE)
        if holder is None:
            gs["ball"].update({"position": {"x": ball[0], "y": ball[1], "z": 0}, "possessionAgentId": None, "isFree": True})
        for team in (0, 1):
            cmds = run(fn, gs, pid, team=team)
            c = cmds[0]
            assert len(cmds) == 1, (d, label)
            assert c["playerId"] == pid and c["teamId"] == team, (d, label, c)
            assert c["parameters"], f"{d}/{label}: empty parameters"
            if c["commandType"] in ("SET_STANCE", "CLEAR_OVERRIDE", "RESET"):
                FAILS.append(f"{d}/{label}: passive command {c['commandType']} "
                             f"(the server needs active commands on >50% of ticks)")
            has_ball = holder == pid and team == 0
            if has_ball and c["commandType"] in OFF_BALL:
                FAILS.append(f"{d}/{label}: off-ball command {c['commandType']} while holding")
            if not has_ball and c["commandType"] in ON_BALL:
                FAILS.append(f"{d}/{label}: on-ball command {c['commandType']} without the ball")
            if d == "ai-gk" and has_ball and c["commandType"] != "GK_DISTRIBUTE":
                FAILS.append(f"ai-gk/{label}: GK in possession returned {c['commandType']}")
            if d == "ai-gk" and c["commandType"] == "MOVE_TO":
                goal_x = -55.0 if team == 0 else 55.0
                off_line = abs(c["parameters"]["target_x"] - goal_x)
                if off_line > 17:
                    FAILS.append(f"ai-gk/{label}: keeper {off_line:.0f} units off his line")
print("  all 50 invocations returned one active, well-formed, possession-legal command")

print()
if FAILS:
    print("FAILURES:")
    for f in FAILS: print("  -", f)
    sys.exit(1)
print("Guard + scrimmage checks pass.")
