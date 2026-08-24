# AI Team (Strands + Memory) — Per-Position Soccer Agents with AgentCore Memory

Five AI agents that each control a single player in a 5v5 soccer match, built with
[Strands Agents SDK](https://github.com/strands-agents/sdk-python) and
[Amazon Bedrock AgentCore Memory](https://docs.aws.amazon.com/bedrock-agentcore/) for
cross-tick history recall.

## What's Different from the Balanced Team?

Each agent uses `AgentCoreMemorySessionManager` (STM) to persist conversation history
across game ticks. This lets agents recall opponent movement patterns, previous
tactical decisions, and game flow from earlier in the match.

Key differences:
- `memory.mode: STM_AND_LTM` in AgentCore config
- `AgentCoreMemorySessionManager` wired into each Strands Agent
- System prompts instruct agents to leverage recalled history
- Requires `MEMORY_ID` environment variable (created once per deployment)

## Team Tactics

This team runs a specific set of role instructions. Each role is expressed **twice** in
`ai-*/src/main.py` — once in the `SYSTEM_PROMPT` (what the LLM is told) and once in the
local `fallback_commands()` (deterministic rules used when the model's reply can't be
parsed or the agent errors), so the tactics hold even on a model timeout.

| Agent | Role | Behaviour |
|---|---|---|
| `ai-gk` (0) | Sweeper keeper | Comes off the line to `INTERCEPT` loose balls, pushes to a high sweeper line when the ball is upfield. Distributes with `GK_DISTRIBUTE` **method `KICK` only — never `THROW`**, and only to MID (2), FWD1 (3) or FWD2 (4), picking whoever is most free and furthest forward. |
| `ai-def` (1) | Ball-winning defender | `INTERCEPT`s in its own half, then releases immediately to 2, 3 or 4 — whichever has the most space (`THROUGH` if they are ahead, else `GROUND`). Never dribbles, never passes back to the keeper. Off the ball it presses the carrier when close, otherwise tight-marks the nearest attacker. |
| `ai-mid` (2) | Shadow forward | Operates centrally (abs(y) <= 12), constantly moving into the most open central pocket to receive. On the ball it feeds FWD1 or FWD2 if either is in space (nearest opponent > 9 units), otherwise it shoots. |
| `ai-fwd1` (3) | Left striker, inside runs | Cycles wide-left (y ~ -18) into the middle (y ~ -1) and back out, using position hysteresis with velocity as the tie-breaker. Shoots as soon as it gets the ball inside 32 units; closes down the opposition's deepest defenders off the ball. |
| `ai-fwd2` (4) | Wing-switching striker | Cycles right (y ~ +18) to left (y ~ -18) and back, across the full width. Shoots on receiving; closes down opposition defenders off the ball. |

Tuning knobs are the named constants at the top of each fallback section
(`SWEEP_RANGE`, `IN_SPACE_THRESHOLD`, `SHOOT_RANGE`, `WIDE_Y`/`INSIDE_Y`, `RIGHT_Y`/`LEFT_Y`, ...).

Two deliberate design notes:

- The shared `lib/fallback.py` configs are **not** modified — they are used by the other five
  sample teams. Each memory agent defines its own `fallback_commands()` and only borrows the
  shared config for its last-resort command.
- Each agent resolves possession locally via `_possession()`, because the game server reuses
  `agentId_0..agentId_4` for **both** teams. The index alone is ambiguous, so whichever
  candidate is nearest the ball is treated as the real holder.

## Architecture

```
agents/
├── lib/                        # Shared library (same as other teams)
└── ai-team-strands-memory/
    ├── ai-coordinator/         # Coordinator — relays user instructions to all agents
    ├── ai-gk/                  # Goalkeeper  (player 0) — Nova Micro + Memory
    ├── ai-def/                 # Defender    (player 1) — Nova Lite  + Memory
    ├── ai-mid/                 # Midfielder  (player 2) — Nova Pro   + Memory
    ├── ai-fwd1/                # Forward 1   (player 3) — Nova Micro + Memory
    ├── ai-fwd2/                # Forward 2   (player 4) — Nova Lite  + Memory
    ├── deploy-all.sh           # Build + deploy script (macOS/Linux)
    ├── deploy-all-windows.ps1  # Build + deploy script (Windows)
    └── README.md
```

## Coordinator Agent

The **ai-coordinator** agent acts as a tactical relay between you and the position agents.
It does not control any player directly. Instead, it:

1. Receives your natural-language instructions (e.g., "press high", "play defensively", "target the left wing")
2. Uses Nova Pro to translate them into position-specific directives
3. Stores the directives in a shared AgentCore Memory session (`match-{team}-COORDINATOR`)
4. Each position agent reads the latest directive on every tick and incorporates it into its decision-making

### Sending instructions

Invoke the coordinator with a JSON payload:

```json
{
  "prompt": "{\"instruction\": \"press high and win the ball back quickly\"}"
}
```

Or simply pass a plain string as the prompt — the coordinator accepts both formats.

### How it flows

```
You (instruction) ──→ ai-coordinator ──→ AgentCore Memory (shared session)
                                              │
      ┌───────────────────────────────────────┼───────────────────────┐
      ▼               ▼              ▼        ▼            ▼          │
   ai-gk          ai-def         ai-mid    ai-fwd1     ai-fwd2       │
   (reads GK      (reads DEF     (reads    (reads      (reads        │
    directive)     directive)     MID dir)   FWD1 dir)   FWD2 dir)    │
```

Each position agent sees the coordinator's instruction prepended to its game state summary, so the LLM naturally factors it into its command selection.

## Prerequisites

- Python 3.10+
- AWS CLI configured with valid credentials
- AWS account with Bedrock model access (Nova Micro, Lite, and/or Pro)
- A Bedrock AgentCore Memory resource (created once via `create_memory.py`)

**macOS/Linux additionally:**
- AgentCore CLI: `pip install bedrock-agentcore-starter-toolkit`
- `rsync` (pre-installed on macOS/Linux)

**Windows additionally:**
- Node.js 18+ with npm
- AgentCore CLI: `npm install -g @aws/agentcore aws-cdk`

## Quick Start

### 1. Create the Memory resource (one-time)

```bash
export AWS_DEFAULT_REGION=us-east-1
python3 create_memory.py
# Note the MEMORY_ID printed — set it as env var or in AgentCore config
```

### 2. Deploy

**macOS / Linux:**
```bash
export MEMORY_ID=<your-memory-id>
AWS_DEFAULT_REGION=us-east-1 ./deploy-all.sh

# Deploy a single agent (coordinator or position agent)
AWS_DEFAULT_REGION=us-east-1 ./deploy-all.sh ai-coordinator
AWS_DEFAULT_REGION=us-east-1 ./deploy-all.sh ai-gk
```

**Windows (PowerShell):**
```powershell
$env:MEMORY_ID = "<your-memory-id>"
$env:AWS_DEFAULT_REGION = "us-east-1"
.\deploy-all-windows.ps1

# Deploy a single agent
.\deploy-all-windows.ps1 -AgentName ai-gk
```

### 3. Local test

```bash
python3 check_tactics.py    # every agent's fallback vs a table of game states
python3 check_guard.py      # bad model output is rejected + scrimmage realism sweep
python3 ai-gk/test_local.py # single-agent smoke test (needs strands installed)
```

`check_tactics.py` and `check_guard.py` need no AWS credentials, no `strands` install
and no `MEMORY_ID` — they stub the runtime and exercise the decision logic directly, so
they run in well under a second. Run both before every deploy.

`check_guard.py` mirrors the checks the match server's validation scrimmage applies:
one well-formed command per tick, parameters never empty, `PASS`/`GK_DISTRIBUTE` always
carrying a valid teammate id, no on-ball command without the ball, no off-ball command
while holding it, GK using `GK_DISTRIBUTE` in possession, and the keeper never straying
more than ~17 units off his line.

### Why the guard exists

`FAILED_CHECKS` from the platform means the agent replied but the reply was not
realistic play. The two observed failures were:

```
GK returned active commands on 1/5 ticks (need >50% to pass)
GK held possession without distributing
DEF returned active commands on 0/5 ticks (need >50% to pass)
```

Four causes are handled in code rather than by hoping the model behaves:

00. **Maintained commands read as holding, not acting.** `MARK`, `PRESS_BALL`,
   `INTERCEPT` and `FOLLOW_PLAYER` are maintained: re-asserting one tick after tick
   gives the server no new action to apply. The defender's old fallback returned `MARK`
   on every tick an opponent had the ball at distance — hence 0/5. Closing down and
   marking are now expressed as `MOVE_TO` with fresh coordinates (`goal_side_of()` puts
   you between your man and your goal; `intercept_point()` runs you at where the ball is
   heading), and the maintained commands are reserved for close-range bursts. `burst_ok()`
   reads the player's `lastAction` so the same maintained command is never issued twice
   running — and `validate_command()` applies the same rule to model output, so the LLM
   cannot spam `MARK` either. The last-resort command is a `MOVE_TO` rather than the
   shared config's passive `SET_STANCE`.

0. **Ticks answered too slowly.** The server invokes each agent roughly every 2s and
   hard-times-out at 5s; a missed tick counts as inactive and the player holds its last
   command. `DECISION_DEADLINE` (default 3.0s, override with `DECISION_DEADLINE_SECONDS`)
   caps how long the model gets — past that the deterministic fallback answers, so every
   tick returns a live command. A call that blew the deadline holds a lock, so the next
   tick never invokes the same Agent concurrently. The prompts were also cut roughly in
   half and scoped to the commands each role may legally use, which cuts latency and
   drift together.

1. **Team-blind possession in the shared summariser.** `lib/state.py`'s
   `summarize_state()` derives `hasBall` from the possession index *without* checking
   which team the holder is on. Both teams use `agentId_0..agentId_4`, so when the
   opposition keeper has the ball our keeper is told `hasBall=True` and returns
   `GK_DISTRIBUTE` with no ball — an instant realism failure, and the same for the
   defender. `create_memory_invoke_handler()` recomputes possession team-safely via
   `resolve_possession()` and rewrites the flag before the model ever sees it.
2. **Model drift.** Nova Micro/Lite will occasionally return `THROW`, an empty
   `parameters` object, a pass to itself, or an off-ball command while in possession.
   `validate_command()` checks every command against the schema and the current
   possession state; anything illegal is dropped and the role's deterministic fallback
   answers instead.
