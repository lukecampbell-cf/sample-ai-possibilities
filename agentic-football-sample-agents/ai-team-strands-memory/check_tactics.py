"""Offline tactical suite for the memory team.

Runs every agent's deterministic fallback through a table of game states and asserts
the intended tactical choice. No AWS calls, no strands install needed.

    python3 check_tactics.py
"""
import copy, importlib.util, json, os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "lib")
if not os.path.isdir(LIB):
    LIB = os.path.join(HERE, "..", "lib")      # full-repo layout: agents/lib
sys.path.insert(0, LIB)
sys.path.insert(0, HERE)


def stub_modules():
    # bedrock_agentcore
    bac = types.ModuleType("bedrock_agentcore")
    rt = types.ModuleType("bedrock_agentcore.runtime")

    class FakeApp:
        class logger:
            info = warn = error = debug = staticmethod(lambda *a, **k: None)
        def entrypoint(self, fn): return fn
        def run(self): pass
    rt.BedrockAgentCoreApp = FakeApp

    mem = types.ModuleType("bedrock_agentcore.memory")
    class MemoryClient:
        def __init__(self, **kw): pass
        def list_events(self, **kw): return []
    mem.MemoryClient = MemoryClient
    integ = types.ModuleType("bedrock_agentcore.memory.integrations")
    st = types.ModuleType("bedrock_agentcore.memory.integrations.strands")
    cfg = types.ModuleType("bedrock_agentcore.memory.integrations.strands.config")
    sm = types.ModuleType("bedrock_agentcore.memory.integrations.strands.session_manager")
    class C:
        def __init__(self, **kw): pass
        def register_hooks(self, *a, **k): pass
    cfg.AgentCoreMemoryConfig = C
    sm.AgentCoreMemorySessionManager = C
    st.AgentCoreMemorySessionManager = C

    # strands
    strands = types.ModuleType("strands")
    class Agent:
        def __init__(self, **kw): pass
        def __call__(self, *a, **k): return "[]"
    strands.Agent = Agent
    models = types.ModuleType("strands.models")
    class BedrockModel:
        def __init__(self, **kw): pass
    models.BedrockModel = BedrockModel

    sys.modules.update({
        "bedrock_agentcore": bac, "bedrock_agentcore.runtime": rt,
        "bedrock_agentcore.memory": mem,
        "bedrock_agentcore.memory.integrations": integ,
        "bedrock_agentcore.memory.integrations.strands": st,
        "bedrock_agentcore.memory.integrations.strands.config": cfg,
        "bedrock_agentcore.memory.integrations.strands.session_manager": sm,
        "strands": strands, "strands.models": models,
    })


stub_modules()
os.environ.setdefault("MEMORY_ID", "test-memory")
os.environ.setdefault("TEAM_ID", "0")

from test_helpers import GAME_STATE  # noqa: E402

VALID = {
    "MOVE_TO": {"target_x", "target_y", "sprint"},
    "PASS": {"target_player_id", "type"},
    "SHOOT": {"aim_location", "power"},
    "SLIDE_TACKLE": {"target_player_id", "sprint", "distance"},
    "GK_DISTRIBUTE": {"target_player_id", "method"},
    "PRESS_BALL": {"intensity"},
    "MARK": {"target_player_id", "tightness"},
    "INTERCEPT": {"aggressive"},
    "FOLLOW_PLAYER": {"target_player_id", "target_team", "distance"},
    "SET_STANCE": {"stance"},
}


def load(agent_dir):
    path = os.path.join(HERE, agent_dir, "src", "main.py")
    for m in ("main",):
        sys.modules.pop(m, None)
    spec = importlib.util.spec_from_file_location("main", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def state(possession=None, holder_team="home", ball=None, me=None,
          my_team="home", my_vel=None):
    """Build a game state.

    possession   — player index in possession, or None for a loose ball
    holder_team  — which team the holder belongs to; the holder is placed ON the
                   ball and the same-index player of the other team is moved away
    me           — (player_index, position) override for the team under test
    """
    gs = copy.deepcopy(GAME_STATE)
    if ball is not None:
        gs["ball"]["position"] = dict(ball)
    ball_pos = gs["ball"]["position"]

    if possession is None:
        gs["ball"]["possessionAgentId"] = None
        gs["ball"]["isFree"] = True
    else:
        gs["ball"]["possessionAgentId"] = f"agentId_{possession}"
        gs["ball"]["isFree"] = False
        other = "away" if holder_team == "home" else "home"
        for pl in gs["players"]:
            if pl["agentId"] != f"agentId_{possession}":
                continue
            if pl["teamCode"] == holder_team:
                pl["position"] = dict(ball_pos)          # holder is on the ball
            elif pl["teamCode"] == other:
                pl["position"] = {"x": ball_pos["x"], "y": ball_pos["y"] + 40}  # clearly not the holder

    if me is not None:
        pid, pos = me
        for pl in gs["players"]:
            if pl["teamCode"] == my_team and pl["agentId"] == f"agentId_{pid}":
                pl["position"] = dict(pos)
                pl["velocity"] = dict(my_vel or {"x": 0, "y": 0})
    return gs


def check(label, cmds, pid, tid):
    assert isinstance(cmds, list) and len(cmds) == 1, f"{label}: expected 1 command, got {cmds}"
    c = cmds[0]
    assert c["playerId"] == pid, f"{label}: wrong playerId {c}"
    assert c["teamId"] == tid, f"{label}: wrong teamId {c}"
    ct = c["commandType"]
    assert ct in VALID, f"{label}: unknown commandType {ct}"
    assert set(c["parameters"]) == VALID[ct], f"{label}: bad params for {ct}: {c['parameters']}"
    print(f"  [{label}] {ct} {json.dumps(c['parameters'])}")
    return c


FAILS = []


def expect(label, c, ct=None, **params):
    if ct and c["commandType"] != ct:
        FAILS.append(f"{label}: expected {ct}, got {c['commandType']}")
        return
    for k, v in params.items():
        if c["parameters"].get(k) != v:
            FAILS.append(f"{label}: expected {k}={v}, got {c['parameters'].get(k)}")


# ---------------------------------------------------------------- GK
print("=== GK (sweeper keeper) ===")
gk = load("ai-gk")
f = gk.fallback_commands
c = check("has ball", f(state(possession=0, ball={"x": -48, "y": 0}, me=(0, {"x": -48, "y": 0})), 0, 0), 0, 0)
expect("has ball", c, "GK_DISTRIBUTE", method="KICK")
assert c["parameters"]["target_player_id"] in (2, 3, 4), "GK must kick to 2/3/4"
c = check("loose ball, 14 units out", f(state(possession=None, ball={"x": -35, "y": 4}, me=(0, {"x": -48, "y": 0})), 0, 0), 0, 0)
expect("loose ball, 14 units out", c, "MOVE_TO", sprint=True)   # run at it, don't sit on INTERCEPT
c = check("loose ball at his feet", f(state(possession=None, ball={"x": -44, "y": 2}, me=(0, {"x": -48, "y": 0})), 0, 0), 0, 0)
expect("loose ball at his feet", c, "INTERCEPT", aggressive=True)
c = check("opp attacking", f(state(holder_team="away", possession=3, ball={"x": -40, "y": 2}, me=(0, {"x": -48, "y": 0})), 0, 0), 0, 0)
c = check("ball upfield", f(state(possession=3, ball={"x": 30, "y": 5}, me=(0, {"x": -48, "y": 0})), 0, 0), 0, 0)
expect("ball upfield", c, "MOVE_TO")
if c["commandType"] == "MOVE_TO":
    assert c["parameters"]["target_x"] > -55 * 0.9, "sweeper should push up when ball is upfield"
# away team version
c = check("away has ball", f(state(possession=0, holder_team="away", ball={"x": 48, "y": 0}, me=(0, {"x": 48, "y": 0}), my_team="away"), 1, 0), 0, 1)
expect("away has ball", c, "GK_DISTRIBUTE", method="KICK")

# ---------------------------------------------------------------- DEF
print("=== DEF (ball-winner) ===")
d = load("ai-def")
f = d.fallback_commands
c = check("has ball", f(state(possession=1, ball={"x": -20, "y": 8}, me=(1, {"x": -20, "y": 8})), 0, 1), 1, 0)
expect("has ball", c, "PASS")
assert c["parameters"]["target_player_id"] in (2, 3, 4), "DEF must release to 2/3/4"
c = check("loose in own half", f(state(possession=None, ball={"x": -25, "y": 0}, me=(1, {"x": -20, "y": 5})), 0, 1), 1, 0)
expect("loose in own half", c, "INTERCEPT")
c = check("opp carrier close", f(state(holder_team="away", possession=3, ball={"x": -18, "y": 6}, me=(1, {"x": -20, "y": 5})), 0, 1), 1, 0)
expect("opp carrier close", c, "PRESS_BALL")
c = check("opp far -> close down", f(state(holder_team="away", possession=3, ball={"x": 30, "y": 6}, me=(1, {"x": -20, "y": 5})), 0, 1), 1, 0)
expect("opp far -> close down", c, "MOVE_TO", sprint=True)      # goal-side position, not a repeated MARK
c = check("mate has ball", f(state(possession=3, ball={"x": 25, "y": -5}, me=(1, {"x": -20, "y": 5})), 0, 1), 1, 0)
expect("mate has ball", c, "MOVE_TO")

# ---------------------------------------------------------------- MID
print("=== MID (shadow forward) ===")
m = load("ai-mid")
f = m.fallback_commands
# forward in space -> pass
gs = state(possession=2, ball={"x": 20, "y": 0}, me=(2, {"x": 20, "y": 0}))
for pl in gs["players"]:
    if pl["teamCode"] == "home" and pl["agentId"] == "agentId_3":
        pl["position"] = {"x": 40, "y": -25}   # far from every away player
    if pl["teamCode"] == "home" and pl["agentId"] == "agentId_4":
        pl["position"] = {"x": 36, "y": 5}     # crowded by away player 4
c = check("fwd in space", f(gs, 0, 2), 2, 0)
expect("fwd in space", c, "PASS", target_player_id=3)
# both forwards crowded -> shoot
gs = state(possession=2, ball={"x": 30, "y": 0}, me=(2, {"x": 30, "y": 0}))
for pl in gs["players"]:
    if pl["teamCode"] == "home" and pl["agentId"] in ("agentId_3", "agentId_4"):
        pl["position"] = {"x": 40, "y": 0}
    if pl["teamCode"] == "away" and pl["agentId"] in ("agentId_1", "agentId_2", "agentId_3"):
        pl["position"] = {"x": 41, "y": 1}
c = check("fwds crowded", f(gs, 0, 2), 2, 0)
expect("fwds crowded", c, "SHOOT")
c = check("loose central", f(state(possession=None, ball={"x": 12, "y": 0}, me=(2, {"x": 8, "y": 2})), 0, 2), 2, 0)
expect("loose central", c, "INTERCEPT")
c = check("find space", f(state(possession=3, ball={"x": 25, "y": -5}, me=(2, {"x": 5, "y": -8})), 0, 2), 2, 0)
expect("find space", c, "MOVE_TO")
if c["commandType"] == "MOVE_TO":
    assert abs(c["parameters"]["target_y"]) <= 12, "MID must stay central"

# ---------------------------------------------------------------- FWD1
print("=== FWD1 (left -> middle -> left) ===")
f1 = load("ai-fwd1")
f = f1.fallback_commands
c = check("has ball in range", f(state(possession=3, ball={"x": 30, "y": -8}, me=(3, {"x": 30, "y": -8})), 0, 3), 3, 0)
expect("has ball in range", c, "SHOOT")
c = check("has ball far out", f(state(possession=3, ball={"x": -10, "y": -8}, me=(3, {"x": -10, "y": -8})), 0, 3), 3, 0)
expect("has ball far out", c, "MOVE_TO", sprint=True)
c = check("wide left -> inside", f(state(possession=2, ball={"x": 5, "y": 0}, me=(3, {"x": 25, "y": -19})), 0, 3), 3, 0)
expect("wide left -> inside", c, "MOVE_TO", target_y=f1.INSIDE_Y)
c = check("inside -> back out", f(state(possession=2, ball={"x": 5, "y": 0}, me=(3, {"x": 25, "y": -1})), 0, 3), 3, 0)
expect("inside -> back out", c, "MOVE_TO", target_y=f1.WIDE_Y)
c = check("mid-transition inward", f(state(possession=2, ball={"x": 5, "y": 0}, me=(3, {"x": 25, "y": -10}), my_vel={"x": 0, "y": 1.5}), 0, 3), 3, 0)
expect("mid-transition inward", c, "MOVE_TO", target_y=f1.INSIDE_Y)
c = check("mid-transition outward", f(state(possession=2, ball={"x": 5, "y": 0}, me=(3, {"x": 25, "y": -10}), my_vel={"x": 0, "y": -1.5}), 0, 3), 3, 0)
expect("mid-transition outward", c, "MOVE_TO", target_y=f1.WIDE_Y)
c = check("close down their defender", f(state(holder_team="away", possession=1, ball={"x": 40, "y": 0}, me=(3, {"x": 25, "y": -12})), 0, 3), 3, 0)
expect("close down their defender", c, "MOVE_TO", sprint=True)
c = check("opp carrier near", f(state(holder_team="away", possession=1, ball={"x": 26, "y": -12}, me=(3, {"x": 25, "y": -12})), 0, 3), 3, 0)
expect("opp carrier near", c, "PRESS_BALL")

# ---------------------------------------------------------------- FWD2
print("=== FWD2 (right -> left -> right) ===")
f2 = load("ai-fwd2")
f = f2.fallback_commands
c = check("has ball in range", f(state(possession=4, ball={"x": 30, "y": 10}, me=(4, {"x": 30, "y": 10})), 0, 4), 4, 0)
expect("has ball in range", c, "SHOOT")
c = check("right -> left", f(state(possession=2, ball={"x": 5, "y": 0}, me=(4, {"x": 25, "y": 19})), 0, 4), 4, 0)
expect("right -> left", c, "MOVE_TO", target_y=f2.LEFT_Y)
c = check("left -> right", f(state(possession=2, ball={"x": 5, "y": 0}, me=(4, {"x": 25, "y": -19})), 0, 4), 4, 0)
expect("left -> right", c, "MOVE_TO", target_y=f2.RIGHT_Y)
c = check("crossing leftward", f(state(possession=2, ball={"x": 5, "y": 0}, me=(4, {"x": 25, "y": 2}), my_vel={"x": 0, "y": -2}), 0, 4), 4, 0)
expect("crossing leftward", c, "MOVE_TO", target_y=f2.LEFT_Y)
c = check("crossing rightward", f(state(possession=2, ball={"x": 5, "y": 0}, me=(4, {"x": 25, "y": 2}), my_vel={"x": 0, "y": 2}), 0, 4), 4, 0)
expect("crossing rightward", c, "MOVE_TO", target_y=f2.RIGHT_Y)
c = check("away team mirror", f(state(possession=2, holder_team="away", ball={"x": -5, "y": 0}, me=(4, {"x": -25, "y": 19}), my_team="away"), 1, 4), 4, 1)
expect("away team mirror", c, "MOVE_TO", target_y=f2.LEFT_Y)

print()
if FAILS:
    print("TACTIC MISMATCHES:")
    for x in FAILS:
        print("  -", x)
    sys.exit(1)
print("All fallback tactics behave as specified.")
