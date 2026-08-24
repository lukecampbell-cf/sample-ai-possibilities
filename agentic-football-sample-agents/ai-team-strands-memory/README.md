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
- A `team_memory` resource is declared in `agentcore/agentcore.json` and created
  by the same `agentcore deploy` that deploys the agents — no separate
  create-memory step
- The CDK stack grants every agent runtime access to the memory and injects its
  ID as the `MEMORY_TEAM_MEMORY_ID` environment variable
- `AgentCoreMemorySessionManager` wired into each Strands Agent
  (`memory_agent_base_cdk.py`, staged into each agent at deploy time)
- System prompts instruct agents to leverage recalled history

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
├── lib/                          # Shared library (same as other teams)
└── ai-team-strands-memory/
    ├── ai-gk/                    # Goalkeeper  (player 0) — Nova Micro + Memory
    ├── ai-def/                   # Defender    (player 1) — Nova Lite  + Memory
    ├── ai-mid/                   # Midfielder  (player 2) — Nova Pro   + Memory
    ├── ai-fwd1/                  # Forward 1   (player 3) — Nova Micro + Memory
    ├── ai-fwd2/                  # Forward 2   (player 4) — Nova Lite  + Memory
    ├── agentcore/                # AgentCore project config (agents + memory)
    │   ├── agentcore.json        # Runtimes + team_memory declaration
    │   └── cdk/                  # CDK app used by `agentcore deploy`
    ├── memory_agent_base_cdk.py  # Memory-aware agent factory (CDK flow)
    ├── deploy_all.py             # Cross-platform deploy script
    ├── destroy_all.py            # Cross-platform teardown script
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
- Node.js 20+ and npm
- AWS CLI configured with valid credentials
- AgentCore CLI and CDK: `npm install -g @aws/agentcore aws-cdk`
- [uv](https://docs.astral.sh/uv/getting-started/installation/) — used by the AgentCore CLI to package Python dependencies
- AWS account with Bedrock model access (Nova Micro, Lite, and/or Pro)
- CDK bootstrap (one-time per account/region): `cdk bootstrap aws://<account-id>/<region>`

Works on macOS, Linux, and Windows (PowerShell) — no WSL required.
No Python packages needed to deploy — `deploy_all.py` uses only the standard library.

## Quick Start

### 1. Deploy (memory + all 5 agents)

```bash
# macOS/Linux
AWS_DEFAULT_REGION=us-east-1 python deploy_all.py
```

```powershell
# Windows PowerShell
$env:AWS_DEFAULT_REGION = "us-east-1"
python deploy_all.py
```

The script checks prerequisites, writes the deploy target, bootstraps CDK if
needed, stages the shared `lib/` and `memory_agent_base_cdk.py` into each agent
directory, and runs `agentcore deploy --yes`. That single deploy creates the
`team_memory` resource, grants the runtimes access to it, and injects
`MEMORY_TEAM_MEMORY_ID` into every agent — nothing to export or configure.

### 2. Local test

```bash
python3 ai-gk/test_local.py
python3 ai-gk/test_local.py --llm  # needs AWS credentials
```

### 3. Teardown

```bash
python destroy_all.py            # remove all 5 agents
python destroy_all.py ai-gk      # remove one agent
```

The memory resource is kept; remove its entry from `agentcore/agentcore.json`
and redeploy (or delete the CloudFormation stack) to delete it.

## Legacy scripts

`deploy-all.sh` / `deploy-all-windows.ps1` (with `create_memory.py` and
`memory_agent_base.py`) are the previous deployment path and still work.
Note the two paths manage **separate resources**: the legacy flow creates a
memory named `AITeamMatchMemory` outside CloudFormation, while this flow
creates `team_memory` inside the stack. Running both against one account
leaves two memory resources and two sets of agent runtimes.
