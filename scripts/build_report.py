#!/usr/bin/env python3
"""Build the technical report as a .docx file using python-docx."""

from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
import json

doc = Document()

# ── Style helpers ──────────────────────────────────────────────────────────
style = doc.styles['Normal']
font = style.font
font.name = 'Calibri'
font.size = Pt(11)

for level in range(1, 4):
    h = doc.styles[f'Heading {level}']
    h.font.name = 'Calibri'
    h.font.color.rgb = RGBColor(0x1D, 0x1B, 0x18)

def add_table(doc, headers, rows, col_widths=None):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Light Grid Accent 1'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Header row
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            p.style = doc.styles['Normal']
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(9)
    # Data rows
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.text = str(val)
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9)
    if col_widths:
        for i, w in enumerate(col_widths):
            for row in table.rows:
                row.cells[i].width = Cm(w)
    return table

def add_code_block(doc, text):
    p = doc.add_paragraph()
    p.style = doc.styles['Normal']
    run = p.add_run(text)
    run.font.name = 'Consolas'
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)

def add_mermaid_diagram(doc, title, mermaid_code):
    """Add a Mermaid diagram as a titled code block."""
    p = doc.add_paragraph()
    run = p.add_run(f"Figure: {title}")
    run.bold = True
    run.font.size = Pt(10)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    add_code_block(doc, f"```mermaid\n{mermaid_code}\n```")

# ═══════════════════════════════════════════════════════════════════════════
# TITLE PAGE
# ═══════════════════════════════════════════════════════════════════════════
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run('Buckshot Roulette: Multi-Agent Reinforcement Learning\nTechnical Report')
run.bold = True
run.font.size = Pt(26)
run.font.color.rgb = RGBColor(0x1D, 0x1B, 0x18)

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run('Environment, Models, Architectures, Hyperparameter Tuning, and Future Work')
run.font.size = Pt(14)
run.font.color.rgb = RGBColor(0x6B, 0x66, 0x5D)

doc.add_paragraph()
doc.add_paragraph()

meta = doc.add_paragraph()
meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = meta.add_run('Repository: https://github.com/h-e19/buckshot-MARL\nBranch: c/report (based on origin/main at 9cd21ad)\nDate: December 2026')
run.font.size = Pt(11)
run.font.color.rgb = RGBColor(0x6B, 0x66, 0x5D)

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# TABLE OF CONTENTS (placeholder - Word will auto-generate if needed)
# ═══════════════════════════════════════════════════════════════════════════
doc.add_heading('Table of Contents', level=1)
toc_items = [
    ('1', 'Introduction'),
    ('1.1', 'The Game: Buckshot Roulette'),
    ('1.2', 'The MARL Idea: Heterogeneous Agents at One Table'),
    ('1.3', 'Models in Scope'),
    ('2', 'The Buckshot Environment'),
    ('2.1', 'Game Rules and Mechanics'),
    ('2.2', 'Observation Space (148 numbers)'),
    ('2.3', 'Action Space (44 discrete actions)'),
    ('2.4', 'Rewards and Episode Termination'),
    ('2.5', 'Seat-Relative Design and PettingZoo AEC Interface'),
    ('3', 'Baseline Opponents (Bots)'),
    ('3.1', 'RandomPolicy'),
    ('3.2', 'HeuristicPolicy'),
    ('3.3', 'HeuristicPlusPolicy'),
    ('3.4', 'Personality Bots: TitForTat, Bully, Kingslayer, Survivor'),
    ('4', 'System Architecture'),
    ('4.1', 'Eight-Component Overview'),
    ('4.2', 'Policy and Learner Contracts'),
    ('4.3', 'Runner: Turn Routing and Transition Stitching'),
    ('4.4', 'League: Opponent Pool and Seating Sampler'),
    ('5', 'Learning Algorithms'),
    ('5.1', 'PPO: Proximal Policy Optimisation'),
    ('5.2', 'DQN: Double Deep Q-Network'),
    ('5.3', 'NFSP: Neural Fictitious Self-Play'),
    ('5.4', 'Algorithm Comparison Summary'),
    ('6', 'Hyperparameter Tuning Screens'),
    ('6.1', 'DQN Tuning Screen (9 runs, 5M moves each)'),
    ('6.2', 'NFSP Tuning Screen (10 runs, 5M moves each)'),
    ('6.3', 'Per-Metric Trajectories at 1M / 2.5M / 5M Moves'),
    ('6.4', 'PPO: Sweep Evidence and Default Retention'),
    ('7', 'Future Work: Heterogeneous Co-Training and Evaluation'),
    ('7.1', 'Co-Training Design'),
    ('7.2', 'Evaluation Protocol'),
    ('7.3', 'Expected Results Structure'),
]
for num, title_text in toc_items:
    p = doc.add_paragraph()
    run = p.add_run(f'{num}  {title_text}')
    run.font.size = Pt(11)
    if '.' not in num:
        run.bold = True

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1: INTRODUCTION
# ═══════════════════════════════════════════════════════════════════════════
doc.add_heading('1  Introduction', level=1)

doc.add_heading('1.1  The Game: Buckshot Roulette', level=2)
doc.add_paragraph(
    'Buckshot Roulette is a turn-based, imperfect-information tabletop game for 2–4 players. '
    'A single shotgun is loaded with a shuffled mix of live and blank shells. All players are told '
    'the total counts (e.g., "3 live, 3 blank") but not the order. On your turn you may use items '
    '(which reveal information, modify the chamber, or affect other players) and then you must shoot: '
    'either yourself or another player. A live shell deals 1 damage (2 if the saw is active); '
    'shooting yourself with a blank lets you keep your turn. When the gun empties it reloads and '
    'fresh items are dealt. The last player alive wins.'
)
doc.add_paragraph(
    'Key properties for reinforcement learning:'
)
bullets = [
    'Turn-based with variable turn lengths (items keep the turn; shots usually end it).',
    'Imperfect information: private knowledge (glass, phone) combines with public counts.',
    'Sparse reward: only finishing place yields non-zero reward (+1, +⅓, −⅓, −1 for 4 players).',
    'Fixed table size: always 4 seats; empty seats in 2–3 player games are zero-padded.',
    'Action space of 44 discrete moves (shoot, use item, jam, steal+use, steal-jam), masked per turn.',
]
for b in bullets:
    doc.add_paragraph(b, style='List Bullet')

doc.add_heading('1.2  The MARL Idea: Heterogeneous Agents at One Table', level=2)
doc.add_paragraph(
    'Standard multi-agent RL often uses homogeneous self-play: one network copied into every seat. '
    'That teaches the agent to beat itself, but it cannot learn to adapt to fundamentally different '
    'opponents. Our goal is to train several distinct learning algorithms—PPO, DQN, NFSP, and '
    '(eventually) Rainbow—each with its own network, optimiser, and inductive bias, and then seat '
    'them together at the same table where all continue learning. Each agent observes not only the '
    'game state but also a seat tag identifying which algorithm (or bot) occupies each seat. '
    'This enables the emergence of algorithm-specific behaviours: ganging up on the strongest learner, '
    'exploiting a predictable heuristic, or learning that a particular opponent retaliates.'
)
doc.add_paragraph(
    'The research questions are:'
)
rq = [
    'Do different algorithms develop distinct, recognisable play styles when trained in isolation?',
    'When co-trained, do they adapt to each other (e.g., target the leader, avoid the retaliator)?',
    'Does the average policy in NFSP provide a more robust opponent than a DQN snapshot?',
    'Can we observe stable emergent conventions (alliances, bullying, grudges) over training time?',
]
for q in rq:
    doc.add_paragraph(q, style='List Bullet')

doc.add_heading('1.3  Models in Scope', level=2)
doc.add_paragraph(
    'This report covers three learning algorithms implemented and tuned to date. '
    'Rainbow is designed but not yet built; it is noted in Section 7 as future work.'
)
add_table(doc,
    ['Algorithm', 'Type', 'Key Characteristic', 'Status'],
    [
        ['PPO', 'On-policy policy gradient', 'GAE advantages, clipped surrogate objective, entropy bonus', 'Implemented, tuned (defaults kept)'],
        ['DQN', 'Off-policy value-based', 'Double DQN, replay buffer, ε-greedy, target network', 'Implemented, tuned (defaults kept)'],
        ['NFSP', 'Off-policy + supervised average policy', 'Best-response DQN + reservoir-sampled average network, mixing η', 'Implemented, tuned (defaults kept)'],
        ['Rainbow', 'Enhanced DQN (6 upgrades)', 'Dueling, n-step, prioritised replay, distributional, noisy nets', 'Designed, not yet implemented'],
    ]
)

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2: THE BUCKSHOT ENVIRONMENT
# ═══════════════════════════════════════════════════════════════════════════
doc.add_heading('2  The Buckshot Environment', level=1)

doc.add_heading('2.1  Game Rules and Mechanics', level=2)
doc.add_paragraph(
    'The environment (buckshot_env.py) implements the multiplayer rules as a PettingZoo AEC '
    '(Agent-Environment Cycle) environment. One episode equals one round: the game ends when only '
    'one player has HP > 0, or after 500 total actions (truncation). The environment version is '
    'buckshot_mp_v3 (observation size 148, action space 44).'
)

doc.add_paragraph('Shell loading:')
shell_bullets = [
    'Each load contains 2–8 shells with at least one live and one blank.',
    'Public knowledge: live and blank counts remaining (decrement as shells fire or are racked).',
    'Private knowledge: magnifying glass reveals the chamber; burner phone reveals a random shell from position 3 onward.',
    'Inverter flips the chamber (live↔blank); public counts track original types, so the "chamber inverted" flag is essential.',
    'Saw doubles the next shot\'s damage (2 HP); survives beer (racking).',
]
for b in shell_bullets:
    doc.add_paragraph(b, style='List Bullet')

doc.add_paragraph('Turn structure:')
turn_bullets = [
    'Turn order starts clockwise (p0→p1→p2→p3). The remote item reverses direction.',
    'Dead players are skipped. A jammed player loses exactly one turn (jam flag clears when the skip is served).',
    'Using an item usually keeps the turn; shooting usually ends it (except blank at self).',
    'If beer empties the gun, the turn ends and a reload occurs immediately.',
]
for b in turn_bullets:
    doc.add_paragraph(b, style='List Bullet')

doc.add_heading('2.2  Observation Space (148 numbers)', level=2)
doc.add_paragraph(
    'Every agent receives a flat 148-element float32 vector, arranged seat-relative: the acting '
    'agent is always offset 0, the next clockwise seat is offset 1, etc. This means one network '
    'can play any seat. The observation comprises four blocks:'
)

add_table(doc,
    ['Block', 'Size', 'Contents'],
    [
        ['Table state (per seat ×4)', '65', 'Per seat (13): current HP, starting HP, jammed flag, phones used this load, counts of 9 items.'],
        ['Public table state', '5', 'Live shells left, blanks left, chamber inverted (0/1), saw active (0/1), direction clockwise (0/1).'],
        ['Known shells (private)', '8', 'One slot per shell from chamber backward: −1 unknown, 0 blank, 1 live. Updated as shells fire/rack; wiped at reload.'],
        ['Recent events', '44', 'Per other seat ×3 (14): shot self, shot me, shot other, damage to me, damage to others, 9 item uses. Then live/blank shells spent since my last turn.'],
        ['Game memory (v3)', '12', 'Per other seat ×3 (4): shots at me, damage to me, steals from me, jams on me. Running totals for the whole game.'],
        ['Seat tags (v3)', '27', 'Per other seat ×3 (9): one-hot over TAG_NAMES (ppo, dqn, nfsp, rainbow, random, heuristic, tit_for_tat, spare2) + frozen bit.'],
        ['Total', '148', ''],
    ]
)

add_mermaid_diagram(doc, 'Observation Layout (148 numbers)', '''
graph LR
    subgraph Obs[Observation: 148 floats]
        A[Table State: 65] --> B[Public: 5]
        B --> C[Known Shells: 8]
        C --> D[Recent Events: 44]
        D --> E[Game Memory: 12]
        E --> F[Seat Tags: 27]
    end
    style A fill:#3a6ea5,color:#fff
    style B fill:#3a6ea5,color:#fff
    style C fill:#7a4fb3,color:#fff
    style D fill:#2f7d4f,color:#fff
    style E fill:#7a4fb3,color:#fff
    style F fill:#b7791f,color:#fff
''')

doc.add_heading('2.3  Action Space (44 discrete actions)', level=2)
doc.add_paragraph(
    'Actions are seat-relative (self, +1, +2, +3). Illegal actions are masked (mask=0) and must '
    'be set to −∞ before sampling. The 44 actions split into five blocks:'
)

add_table(doc,
    ['Block', 'Count', 'Description', 'Keeps Turn?'],
    [
        ['Shoot player', '4', 'self, +1, +2, +3', 'Only blank at self'],
        ['Use own item (untargeted)', '7', 'saw, glass, cigs, beer, phone, inverter, remote', 'Yes'],
        ['Jam player', '3', '+1, +2, +3 (if alive, not already jammed)', 'Yes'],
        ['Steal item + use', '21', '7 items × 3 opponent seats (adrenaline)', 'Yes*'],
        ['Steal jammer + jam', '9', '3 victim seats × 3 jam targets', 'Yes*'],
        ['Total', '44', '', ''],
    ]
)

add_mermaid_diagram(doc, 'Action Space Breakdown (44 actions)', '''
graph TD
    A[Action Index 0-43] --> B[Shoot: 0-3]
    A --> C[Use Item: 4-10]
    A --> D[Jam: 11-13]
    A --> E[Steal+Use: 14-34]
    A --> F[Steal+Jam: 35-43]
    style B fill:#c2412d,color:#fff
    style C fill:#b7791f,color:#fff
    style D fill:#7a4fb3,color:#fff
    style E fill:#2f7d4f,color:#fff
    style F fill:#2a8a8a,color:#fff
''')

doc.add_heading('2.4  Rewards and Episode Termination', level=2)
doc.add_paragraph(
    'Rewards are place-based, zero-sum, and only non-zero at game end:'
)
add_table(doc,
    ['Players', '1st', '2nd', '3rd', '4th'],
    [
        ['2', '+1', '−1', '—', '—'],
        ['3', '+1', '0', '−1', '—'],
        ['4', '+1', '+⅓', '−⅓', '−1'],
    ]
)
doc.add_paragraph(
    'A player\'s place is fixed the moment they die (first to die = last place). Truncation at '
    '500 actions splits the remaining places evenly among survivors. No reward is given for damage, '
    'healing, or item use during the game.'
)

doc.add_heading('2.5  Seat-Relative Design and PettingZoo AEC Interface', level=2)
doc.add_paragraph(
    'The environment implements the PettingZoo AEC API: env.step(action) advances one agent; '
    'env.last() returns (obs, reward, terminated, truncated, info) for the next agent. '
    'Observations and actions are seat-relative, so a single network plays any seat. '
    'The environment also emits an event log (env.events) recording every action with the full '
    'pre-action table state, enabling behaviour analysis (behavior.py).'
)

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3: BASELINE OPPONENTS (BOTS)
# ═══════════════════════════════════════════════════════════════════════════
doc.add_heading('3  Baseline Opponents (Bots)', level=1)
doc.add_paragraph(
    'Non-learning policies serve as fixed baselines, league occupants, and evaluation opponents. '
    'All implement the Policy protocol (act, save, load) and register under TAG_NAMES. '
    'Each bot has a tag slot so agents can recognise them at mixed tables.'
)

doc.add_heading('3.1  RandomPolicy (tag: random)', level=2)
doc.add_paragraph(
    'Picks uniformly among legal actions. No tag (shows only the frozen bit in the tag block). '
    'Serves as the absolute baseline; a random player wins 25% of 4-player games.'
)

doc.add_heading('3.2  HeuristicPolicy (tag: heuristic)', level=2)
doc.add_paragraph(
    'A fixed rule-based agent that reads the observation directly. Decision priority:'
)
heuristic_rules = [
    'Below starting HP → smoke (cigarettes).',
    'Chamber unknown (0 < p_live < 1) → glass, or steal glass with adrenaline.',
    'Sure blank (p_live = 0) → invert if possible, else shoot self (keeps turn).',
    'Sure live (p_live = 1) → saw (or steal saw), then shoot weakest opponent.',
    'Holding a jammer → jam the strongest opponent.',
    'Still unsure → phone, then shoot self if p_live < 0.5, else weakest opponent.',
]
for r in heuristic_rules:
    doc.add_paragraph(r, style='List Bullet')
doc.add_paragraph(
    'p_live is computed from public shell counts and private known-shell slots, accounting for '
    'the inverter flag. This bot is the primary baseline every learner must beat.'
)

doc.add_heading('3.3  HeuristicPlusPolicy (tag: heuristic)', level=2)
doc.add_paragraph(
    'A significantly stronger heuristic occupying the same tag slot ("heuristic") as the base '
    'heuristic. It was tuned by playing ~50 variants (3,000 games each) against trained PPO and DQN. '
    'Key enhancements over HeuristicPolicy:'
)
plus_rules = [
    'Saw on gun → commit to the shot immediately.',
    'Hurt → smoke or steal cigs.',
    'Chamber unknown → glass or steal glass.',
    'Sure blank → invert and shoot, else shoot self.',
    'Sure live → shoot chosen opponent (see targeting below).',
    'Unsure → phone (if informative), invert likely blank, rack middling shell with beer (risk-free shoot-self), shoot self on very likely blank, otherwise shoot opponent with saw from 50% live.',
    'Opponent targeting: kills first, then by configurable score (HP deficit, acting late = can\'t hit back soon, hostility = shots aimed at me).',
    'Jams the target before shooting (so target can\'t hit back next turn).',
]
for r in plus_rules:
    doc.add_paragraph(r, style='List Bullet')
doc.add_paragraph(
    'All behaviours are controlled by PLUS_DEFAULTS (18 parameters), enabling personality variants '
    'by changing only a few settings.'
)

doc.add_heading('3.4  Personality Bots (distinct tag slots)', level=2)
doc.add_paragraph(
    'Four bots inherit from HeuristicPlusPolicy with one opinion "turned up", each in its own tag '
    'slot. This lets learners distinguish them by tag and learn behaviour-specific replies.'
)
add_table(doc,
    ['Bot', 'Tag', 'Defining Trait', 'Key Parameter Overrides'],
    [
        ['TitForTatPolicy', 'tit_for_tat', 'Shoots back at whoever shot it since last turn (then game-total hostility)', 'target="attacker"'],
        ['BullyPolicy', 'bully', 'Always targets the lowest-HP opponent after kills', 'target="weakest"'],
        ['KingslayerPolicy', 'kingslayer', 'Always targets the highest-HP opponent after kills', 'target="leader"'],
        ['SurvivorPolicy', 'survivor', 'Jams biggest threat before every shot; jams next actor when weak on ≤2 HP; shoots self up to 40% live (30% on 1 HP)', 'jam="threat", jam_when="always", defend_hp=2, self_below=0.4, self_below_hp1=0.3'],
    ]
)

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4: SYSTEM ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════════════
doc.add_heading('4  System Architecture', level=1)

doc.add_heading('4.1  Eight-Component Overview', level=2)
doc.add_paragraph(
    'The training system consists of eight loosely-coupled components. The diagram below shows '
    'data flow; each component is owned by one lane (A: Env & Eval, B: Runner & PPO, C: DQN/NFSP).'
)

add_mermaid_diagram(doc, 'System Architecture (8 Components)', '''
graph TD
    Env[① Env × K\nparallel processes\n+ event log] -->|obs, mask| Runner[③ Runner\nroutes turns\nbuilds transitions]
    Pol[② Policies\nPPO·DQN·NFSP·Rainbow\nheuristic bots] -->|actions| Runner
    Runner -->|transitions| Buf[④ Buffers\none per learner\nReplay / Reservoir / PPO batch]
    Buf -->|batches| Lrn[⑤ Learners\nPPO·DQN·NFSP·Rainbow\nupdate networks]
    Lrn -->|new weights| Pol
    League[⑥ League / Matchmaker\nwho sits where] -->|seating| Runner
    Runner -.->|opponents| League
    Pool[⑦ Checkpoint Pool\nfrozen snapshots] -->|snapshots| League
    Lrn -.->|snapshot| Pool
    Eval[⑧ Evaluation\nratings + behaviour] -->|frozen agents| Pool
    Env -.->|events| Beh[behavior.py\nreads event logs]
    style Env fill:#3a6ea5,color:#fff
    style Runner fill:#1d1b18,color:#fff
    style Pol fill:#7a4fb3,color:#fff
    style Buf fill:#2f7d4f,color:#fff
    style Lrn fill:#2f7d4f,color:#fff
    style League fill:#b7791f,color:#fff
    style Pool fill:#b7791f,color:#fff
    style Eval fill:#b7791f,color:#fff
    style Beh fill:#3a6ea5,color:#fff
''')

doc.add_heading('4.2  Policy and Learner Contracts (marl/types.py)', level=2)
doc.add_paragraph(
    'All components communicate through two Protocol classes defined in marl/types.py. '
    'Changing these requires review from both other lanes.'
)
add_code_block(doc, '''# marl/types.py: shared contracts

@dataclass
class Transition:
    obs: np.ndarray            # (obs_dim,) float32
    mask: np.ndarray           # (n_actions,) int8
    action: int
    reward: float
    next_obs: np.ndarray
    next_mask: np.ndarray
    terminated: bool
    truncated: bool
    game_id: int
    seat: str                  # "p0".."p3"
    extras: dict               # learner-specific: log_prob, value, etc.

class Policy(Protocol):
    name: str
    algo: str                  # registry key for loading checkpoints
    learning: bool
    def act(self, obs, mask, explore=True) -> tuple[np.ndarray, list[dict]]: ...
    def save(self, path): ...
    @classmethod
    def load(cls, path) -> "Policy": ...

class Learner(Protocol):
    policy: Policy
    def add(self, transitions: list[Transition]): ...
    def ready(self) -> bool: ...
    def update(self) -> dict[str, float]: ...''')

doc.add_heading('4.3  Runner: Turn Routing and Transition Stitching (marl/runner.py)', level=2)
doc.add_paragraph(
    'The runner is the central coordinator. Each tick it:'
)
runner_steps = [
    'Collects "who acts next" from all K parallel environments.',
    'Groups requests by policy so each network runs once on a batch (much faster than one-at-a-time).',
    'Calls policy.act(obs_batch, mask_batch) → actions + per-row extras.',
    'Scatters actions back to the correct environments.',
    'Stitches transitions: each seat has one "open" transition from its last move; when that seat next receives an observation, the transition is closed with reward, next_obs, next_mask, done flags.',
    'Rewards are exactly what the seat collected since its last move (PettingZoo\'s env.last() provides this).',
    'Dead seats are closed immediately with place reward. Truncation (500-action cap) passes truncated=True so the learner uses its value estimate instead of 0.',
    'Transitions are routed to the buffer of whichever policy sat in that seat; frozen policies and bots discard them.',
]
for s in runner_steps:
    doc.add_paragraph(s, style='List Bullet')

doc.add_paragraph(
    'Unit tests with scripted games verify exact transition contents per seat. '
    'This is the most bug-prone component because errors don\'t crash—they just cause slow/strange learning.'
)

doc.add_heading('4.4  League: Opponent Pool and Seating Sampler (marl/league.py)', level=2)
doc.add_paragraph(
    'The League decides the seating for every new game. It maintains:'
)
league_items = [
    'A list of learning policies (one per algorithm in co-training).',
    'A pool of frozen snapshots (max_snapshots, favouring recent ones).',
    'A list of bots (RandomPolicy, HeuristicPlusPolicy, personality bots).',
    'Share weights: latest, past, bot (e.g., 0.5 / 0.4 / 0.1 for self-play; 0.7 / 0.1 / 0.2 for co-training).',
]
for i in league_items:
    doc.add_paragraph(i, style='List Bullet')
doc.add_paragraph(
    'Each seat is sampled independently. At least one learning seat per game is guaranteed. '
    'When multiple learners co-train, balance_weights() seats lagging learners more often '
    'so they reach their move budget together. Every game with >1 policy type gets seat tags; '
    'pure self-play has no tags (see seat_identity_explainer.html, Part 5).'
)

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5: LEARNING ALGORITHMS
# ═══════════════════════════════════════════════════════════════════════════
doc.add_heading('5  Learning Algorithms', level=1)

doc.add_heading('5.1  PPO: Proximal Policy Optimisation', level=2)
doc.add_paragraph(
    'PPO is the main workhorse (lane B). Adapted from CleanRL with action masking and entropy '
    'over legal moves only. The network is an MLP with separate policy and value heads.'
)

doc.add_heading('Network Architecture', level=3)
add_mermaid_diagram(doc, 'PPO Actor-Critic Network', '''
graph LR
    Input[148 obs] --> FC1[Linear 148→256\nReLU]
    FC1 --> FC2[Linear 256→256\nReLU]
    FC2 --> Pi[Policy Head\nLinear 256→44]
    FC2 --> V[Value Head\nLinear 256→1]
    Pi --> Mask[Masked Logits\nillegal = -1e8]
    Mask --> Softmax[Softmax over legal]
    Softmax --> Action[Sample / Argmax]
    style Input fill:#3a6ea5,color:#fff
    style FC1 fill:#b7791f,color:#fff
    style FC2 fill:#b7791f,color:#fff
    style Pi fill:#2f7d4f,color:#fff
    style V fill:#2f7d4f,color:#fff
''')

add_table(doc,
    ['Component', 'Specification'],
    [
        ['Network', 'MLP [256, 256], separate policy & value heads'],
        ['Input', '148 (silence_tag_inputs on first layer)'],
        ['Output (policy)', '44 logits → masked softmax'],
        ['Output (value)', 'Scalar V(s) ∈ [−1, +1]'],
        ['Optimiser', 'Adam, lr=3e-4 (decaying)'],
        ['γ (discount)', '0.99'],
        ['GAE λ', '0.95'],
        ['Clip ε', '0.2'],
        ['Epochs per batch', '4'],
        ['Minibatch size', '1024'],
        ['Rollout length', '8192 transitions'],
        ['Entropy coefficient', '0.01'],
        ['VF coefficient', '0.5'],
        ['Max grad norm', '0.5'],
    ]
)

doc.add_paragraph('Learning flow:')
ppo_flow = [
    'Collect a fresh on-policy batch (rollout transitions from current policy).',
    'Compute advantages with GAE over each seat\'s own move sequence (game_id + seat).',
    'Update for 4 epochs over minibatches: clipped surrogate loss + entropy bonus + value loss.',
    'Throw the batch away (on-policy).',
]
for f in ppo_flow:
    doc.add_paragraph(f, style='List Bullet')

doc.add_heading('5.2  DQN: Double Deep Q-Network', level=2)
doc.add_paragraph(
    'DQN (lane C, originally lane A) learns a Q-value for each action: "how well will I finish '
    'if I take this move now and play optimally after?". It uses a replay buffer for sample efficiency '
    'and a target network for stability.'
)

doc.add_heading('Network Architecture', level=3)
add_mermaid_diagram(doc, 'DQN Q-Network', '''
graph LR
    Input[148 obs] --> FC1[Linear 148→256\nReLU]
    FC1 --> FC2[Linear 256→256\nReLU]
    FC2 --> Q[Q Head\nLinear 256→44]
    Q --> Mask[Masked Logits\nillegal = -1e8]
    Mask --> Act[ε-greedy: max legal or random legal]
    style Input fill:#3a6ea5,color:#fff
    style FC1 fill:#b7791f,color:#fff
    style FC2 fill:#b7791f,color:#fff
    style Q fill:#2f7d4f,color:#fff
''')

add_table(doc,
    ['Component', 'Specification'],
    [
        ['Network', 'MLP [256, 256], single Q-head (44 outputs)'],
        ['Input', '148 (silence_tag_inputs on first layer)'],
        ['Output', 'Q(s, a) for all 44 actions'],
        ['Replay buffer', '200,000 transitions (int8 obs, bool mask, int64 action)'],
        ['Buffer stores', '(obs, mask, action, reward, next_obs, next_mask, terminated, truncated)'],
        ['Optimiser', 'Adam, lr=1e-4'],
        ['Batch size', '256'],
        ['Warmup', '20,000 transitions before learning starts'],
        ['Train every', '64 new transitions (≈4 uses each)'],
        ['Learn every', '4,096 transitions (log interval)'],
        ['Target network', 'Hard update every 2,000 gradient steps (~128k moves)'],
        ['Exploration', 'ε-greedy: 1.0 → 0.05 over 1,000,000 learner moves'],
        ['Loss', 'Huber (smooth L1)'],
        ['Double DQN', 'Online net picks argmax; target net scores it'],
        ['Max grad norm', '10.0'],
    ]
)

doc.add_paragraph('Key safeguards:')
dqn_safeguards = [
    'Replay buffer breaks correlation between consecutive moves.',
    'Target network (frozen copy) provides stable TD targets.',
    'Double DQN avoids overestimation bias.',
    'Huber loss + gradient clipping limits outlier updates.',
    'Action masking applied at act time AND when computing max_a\' Q(s\', a\') for targets.',
]
for s in dqn_safeguards:
    doc.add_paragraph(s, style='List Bullet')

doc.add_paragraph(
    'Weakness in our setting: the replay buffer holds games against older opponents. '
    'When opponents keep changing (self-play, co-training), old data misleads the Q-function. '
    'This instability is exactly what NFSP addresses.'
)

doc.add_heading('5.3  NFSP: Neural Fictitious Self-Play', level=2)
doc.add_paragraph(
    'NFSP (lane C) runs two networks side by side on top of the DQN architecture:'
)

doc.add_heading('Dual-Network Architecture', level=3)
add_mermaid_diagram(doc, 'NFSP Dual Network', '''
graph TD
    Input[148 obs] --> BR[Best-Response Net\n(identical to DQN Q-net)]
    Input --> AVG[Average-Policy Net\nMLP 148→256→256→44]
    
    BR --> BRBuf[Replay Buffer\n200k transitions]
    BRBuf --> BRUpdate[DQN Update\nHuber loss]
    
    BR -->|greedy action| Reservoir[Reservoir Buffer\n1M rows: obs, mask, greedy_action]
    Reservoir --> AVGUpdate[Supervised Update\nCross-entropy vs greedy action]
    
    BR -.->|η=0.1| Play[Play Selection]
    AVG -.->|1-η=0.9| Play
    Play --> Act[Masked Softmax / Argmax]
    
    style BR fill:#c2412d,color:#fff
    style AVG fill:#2f7d4f,color:#fff
    style Reservoir fill:#b7791f,color:#fff
    style BRBuf fill:#7a4fb3,color:#fff
''')

add_table(doc,
    ['Component', 'Specification'],
    [
        ['Best-response net', 'Identical to DQN: MLP [256, 256] → 44 Q-values'],
        ['Average-policy net', 'MLP [256, 256] → 44 logits (classifier over greedy BR actions)'],
        ['Shared input', '148 (silence_tag_inputs on both first layers)'],
        ['Mixing parameter η', '0.1 (probability of playing best-response on a training move)'],
        ['Evaluation mode', '"sample" (true mixed strategy) or "argmax" (side check)'],
        ['Reservoir buffer', '1,000,000 rows (obs, mask, greedy BR action); uniform sample of whole run'],
        ['Reservoir growth', '~100k rows per 1M moves at η=0.1 (fills at ~10M moves)'],
        ['Average-policy optimiser', 'Adam, lr=1e-4, batch=256'],
        ['Average-policy warmup', '2,000 reservoir rows before supervised learning starts'],
        ['Average-policy loss', 'Cross-entropy (greedy BR action as target)'],
        ['DQN settings inherited', 'lr=1e-4, γ=0.99, buffer=200k, batch=256, target_every=2000, ε over 1M'],
    ]
)

doc.add_paragraph('Why NFSP for Buckshot:')
nfsp_why = [
    'Hidden information (shell order, private peeks) makes best-reply learning unstable.',
    'The average policy approximates a Nash equilibrium strategy in fictitious self-play.',
    'Frozen snapshots (league) and evaluation always use the average policy—harder to exploit.',
    'Reservoir buffer ensures the average policy sees the whole training history, not just recent games.',
]
for w in nfsp_why:
    doc.add_paragraph(w, style='List Bullet')

doc.add_heading('5.4  Algorithm Comparison Summary', level=2)
add_table(doc,
    ['Property', 'PPO', 'DQN', 'NFSP'],
    [
        ['Paradigm', 'On-policy policy gradient', 'Off-policy value-based', 'Off-policy + supervised average'],
        ['Data efficiency', 'Low (throws away batch)', 'High (replay buffer)', 'High (replay + reservoir)'],
        ['Stability in self-play', 'High (clip, GAE)', 'Lower (moving targets)', 'Higher (average policy smooths)'],
        ['Exploration', 'Entropy bonus', 'ε-greedy', 'ε-greedy (BR) + mixed strategy (avg)'],
        ['Evaluation policy', 'Current policy (deterministic)', 'Greedy Q (ε=0.05)', 'Average policy (sample/argmax)'],
        ['Memory of past play', 'None (on-policy)', 'Replay buffer (recent)', 'Reservoir (entire run)'],
        ['Suited for hidden info', 'Moderate', 'Lower', 'Designed for it'],
        ['Tag input handling', 'silence_tag_inputs', 'silence_tag_inputs', 'silence_tag_inputs (both nets)'],
        ['Default win rate vs random (5M)', '~0.86 (30M)', '0.835', '0.812'],
    ]
)

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 6: HYPERPARAMETER TUNING SCREENS
# ═══════════════════════════════════════════════════════════════════════════
doc.add_heading('6  Hyperparameter Tuning Screens', level=1)

doc.add_paragraph(
    'Both DQN and NFSP were tuned with short screens (5M moves, seed 1) before committing to '
    'long runs on seeds 1 and 2. The decision rule: adopt a change only if it beats the default '
    'by more than ~1 point averaged over the last several evaluation checks (≈PPO\'s seed-to-seed '
    'spread). PPO itself did a 14-run sweep but kept defaults because seeds mattered ~as much as settings.'
)

doc.add_heading('6.1  DQN Tuning Screen (9 runs, 5M moves each)', level=2)
doc.add_paragraph(
    'Config: configs/dqn_screen.toml. Base: configs/selfplay_dqn.toml. '
    'Parallel = 9 (one batch on one laptop). Fixed: network [256,256], γ=0.99, batch=256, Double DQN on. '
    'Screened: learning rate, ε-greedy fall schedule, target network refresh, replay buffer size. '
    'Results (win rate vs 3 random players, settled = average of last 6 checks at 3.75–5M moves):'
)

add_table(doc,
    ['Run', 'Settled', 'vs Default', 'at 1M', 'at 2.5M', 'First ≥ 0.75'],
    [
        ['buffer 1M', '0.838', '+0.2', '0.71', '0.81', '1.25M'],
        ['default', '0.835', '0.0', '0.75', '0.85', '1.0M'],
        ['target every 500', '0.835', '0.0', '0.78', '0.83', '0.5M'],
        ['buffer 50k', '0.833', '−0.3', '0.78', '0.79', '1.0M'],
        ['ε over 0.25M', '0.831', '−0.4', '0.70', '0.85', '1.25M'],
        ['ε over 3M', '0.830', '−0.5', '0.72', '0.80', '1.25M'],
        ['lr 3e-4', '0.820', '−1.5', '0.76', '0.83', '1.0M'],
        ['lr 3e-5', '0.809', '−2.6', '0.72', '0.78', '0.75M'],
        ['target every 8,000', '0.803', '−3.2', '0.51', '0.72', '2.75M'],
    ]
)

doc.add_paragraph(
    'Decision: keep the defaults. No change clears the ~1 point bar. Target refresh every 500 '
    'learns fastest (0.75 by 0.5M) but settles at the same level; it was +1.6 ahead at 4.5M and '
    'dropped back by 5M—exactly the noise the "several checks" rule guards against. Clearly worse: '
    'target every 8,000 (slow start, lowest at 5M) and lr 3e-5. The rest sit within a point of the '
    'default, inside PPO\'s seed spread. DQN meets its Sprint 1 bar (≥0.80) on seed 1. '
    'NFSP inherits these defaults.'
)

doc.add_heading('6.2  NFSP Tuning Screen (10 runs, 5M moves each)', level=2)
doc.add_paragraph(
    'Config: configs/nfsp_screen.toml. Base: configs/selfplay_nfsp.toml (inherits DQN defaults). '
    'Parallel = 4 (one per physical core on the 4-core laptop). Screened NFSP-only knobs: '
    'mixing η, average-policy learning rate, average-policy batch, reservoir size. '
    'Results (win rate vs 3 random players, settled = average of last 6 checks at 3.75–5M moves):'
)

add_table(doc,
    ['Run', 'Settled', 'vs Default', 'Place', 'at 1M', 'at 2.5M', 'First ≥ 0.75'],
    [
        ['η 0.3', '0.815', '+0.4', '1.33', '0.69', '0.75', '2.5M'],
        ['default', '0.812', '0.0', '1.35', '0.65', '0.78', '1.5M'],
        ['avg lr 3e-4', '0.807', '−0.5', '1.36', '0.69', '0.75', '2.25M'],
        ['η 0.2', '0.803', '−0.9', '1.36', '0.69', '0.73', '1.75M'],
        ['avg batch 512', '0.803', '−0.9', '1.37', '0.72', '0.80', '1.75M'],
        ['reservoir 50k', '0.794', '−1.8', '1.40', '0.65', '0.75', '2.25M'],
        ['reservoir 300k', '0.793', '−1.9', '1.38', '0.65', '0.78', '1.5M'],
        ['avg lr 3e-5', '0.787', '−2.5', '1.40', '0.65', '0.74', '3.0M'],
        ['avg batch 128', '0.786', '−2.6', '1.40', '0.69', '0.76', '2.0M'],
        ['η 0.05', '0.778', '−3.3', '1.41', '0.70', '0.75', '2.25M'],
    ]
)

doc.add_paragraph(
    'Decision: keep the defaults. No change clears the ~1 point bar. η 0.3 is nominally first '
    'on both columns, but +0.4 points is half a standard error of a six-check mean (a 400-game '
    'check is worth ~2 points), and it does not justify a separate 30M pair. The only clear '
    'regression is η 0.05 (−3.3, ~4 standard errors): too few best-response moves reach the average net. '
    'η 0.2 and 0.3 also fill the 1M reservoir inside 5M moves (999k and 1.00M), where the default '
    '0.1 only reaches ~498k—so reservoir capacity is not yet the limit.'
)

doc.add_paragraph(
    'Important finding: Low supervised loss is not better play. Reservoir 50k has the best-looking '
    'supervised numbers (loss 0.864, accuracy 0.690, entropy 0.971) by memorising recent play, '
    'and sits 1.8 points down: a narrow average net is easy to fit and easy to exploit. '
    'avg lr 3e-4 also fits best (loss 1.201, accuracy 0.542) and does not play better.'
)

doc.add_paragraph(
    'Training dynamics (default): ε falls 1.0 → 0.05 over the first 1M moves; RL loss stays flat '
    'at 0.009–0.017 while q_mean rises 0.00 → 0.47; the average net settles at loss ~1.26, '
    'accuracy ~0.51, entropy ~1.27 nats (≈3.6 effective actions out of 44), so it learns a real '
    'mixed strategy rather than collapsing. Unlike DQN, win rate is still climbing at 5M '
    '(0.812 / 0.843 / 0.840 at 4M / 4.5M / 5M), which is why the long runs are still worth doing.'
)

doc.add_paragraph(
    'Against DQN: DQN\'s default settled at 0.835 on the same screen, ~2 points ahead of NFSP\'s '
    '0.812 at 5M. NFSP is scored while sampling its average policy rather than playing a sharp best '
    'reply, so the vs-random number undersells it; whether the average is harder to exploit is for '
    'the tournament and the 30M runs. Reservoir size is the one thing this screen cannot settle: '
    'at 30M even the 1M default will wrap (η 0.1 adds ~100k rows per 1M moves), so the long runs '
    'are the first real test of it.'
)

doc.add_heading('6.3  Per-Metric Trajectories at 1M / 2.5M / 5M Moves', level=2)
doc.add_paragraph(
    'The tables below show the win-rate trajectory for each hyperparameter variant at three '
    'key checkpoints during the 5M-move screen. This reveals which settings learn fast vs. which '
    'sustain improvement, and whether early leads hold.'
)

doc.add_heading('DQN: Win Rate vs 3 Random Players', level=3)
add_table(doc,
    ['Run', '1M moves', '2.5M moves', '5M moves (settled)'],
    [
        ['default', '0.75', '0.85', '0.835'],
        ['buffer 1M', '0.71', '0.81', '0.838'],
        ['target every 500', '0.78', '0.83', '0.835'],
        ['buffer 50k', '0.78', '0.79', '0.833'],
        ['ε over 0.25M', '0.70', '0.85', '0.831'],
        ['ε over 3M', '0.72', '0.80', '0.830'],
        ['lr 3e-4', '0.76', '0.83', '0.820'],
        ['lr 3e-5', '0.72', '0.78', '0.809'],
        ['target every 8,000', '0.51', '0.72', '0.803'],
    ]
)

doc.add_heading('NFSP: Win Rate vs 3 Random Players', level=3)
add_table(doc,
    ['Run', '1M moves', '2.5M moves', '5M moves (settled)'],
    [
        ['default', '0.65', '0.78', '0.812'],
        ['η 0.3', '0.69', '0.75', '0.815'],
        ['avg lr 3e-4', '0.69', '0.75', '0.807'],
        ['η 0.2', '0.69', '0.73', '0.803'],
        ['avg batch 512', '0.72', '0.80', '0.803'],
        ['reservoir 50k', '0.65', '0.75', '0.794'],
        ['reservoir 300k', '0.65', '0.78', '0.793'],
        ['avg lr 3e-5', '0.65', '0.74', '0.787'],
        ['avg batch 128', '0.69', '0.76', '0.786'],
        ['η 0.05', '0.70', '0.75', '0.778'],
    ]
)

doc.add_heading('Key Trajectory Observations', level=3)
traj_obs = [
    'DQN: target_every=500 starts fast (0.78 at 1M) but plateaus; default catches up by 2.5M. lr 3e-4 starts well but diverges slightly by 5M. target_every=8000 catastrophically slow (0.51 at 1M).',
    'NFSP: η 0.3 and 0.2 start slower than default at 1M but close the gap by 2.5M; η 0.05 never catches up. avg_batch=512 starts fast (0.72 at 1M) but settles below default. Reservoir size shows no separation at 5M (all ~0.79–0.80) because none are full yet—this is a 30M question.',
    'Both screens: early ranking (1M) correlates imperfectly with final (5M). Rank correlation ~0.77 for PPO; similar pattern here. The "judge after ε falls" rule is essential.',
]
for o in traj_obs:
    doc.add_paragraph(o, style='List Bullet')

doc.add_heading('6.4  PPO: Sweep Evidence and Default Retention', level=2)
doc.add_paragraph(
    'PPO did a 14-run sweep (4 base seeds × several settings) in Sprint 1. Key findings from '
    'training_plan.html Part 8 and sprints.html:'
)
ppo_findings = [
    'For PPO, seeds mattered about as much as settings. The 4 base seeds spread ~1 point (0.850–0.859); most single setting changes landed inside that spread.',
    'Short runs catch bad settings: rank correlation between 2–5M and 20–30M win rates is 0.77; the 4 worst early were exactly the 4 worst at the end.',
    'Learning levels off around 30M moves. A 60M run gained nothing after 30M.',
    'The bar is concrete: PPO wins ~0.86 vs 3 random players, and in a 4,000-game tournament every PPO run finished ahead of the heuristic bot (mean place 2.32–2.55 vs heuristic\'s 2.73).',
    'Behaviour profile: PPO shoots itself only when the shell is surely blank (92%), leans slightly towards the weakest opponent (~1.2–1.3×), and barely retaliates (~1.0).',
    'Decision: PPO keeps its default settings and proceeds with base-s1 and base-s2 (seeds 1 and 2).',
]
for f in ppo_findings:
    doc.add_paragraph(f, style='List Bullet')

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 7: FUTURE WORK — HETEROGENEOUS CO-TRAINING AND EVALUATION
# ═══════════════════════════════════════════════════════════════════════════
doc.add_heading('7  Future Work: Heterogeneous Co-Training and Evaluation', level=1)
doc.add_paragraph(
    'This section outlines the structure for the co-training phase (Sprint 3). No content is filled '
    'in yet; these are the planned sections, metrics, and deliverables. Implementation exists in '
    'marl/cotrain.py and configs/cotrain_balanced.toml / cotrain_strong.toml on origin/main.'
)

doc.add_heading('7.1  Co-Training Design', level=2)
doc.add_paragraph(
    'The co-training loop (marl/cotrain.py) runs multiple learners (PPO, DQN, NFSP) simultaneously '
    'at the same tables. Each learner has its own network, optimiser, buffer, and move budget. '
    'Key design points:'
)
cotrain_design = [
    'Equal move budgets: every learner trains on run.moves_per_learner of its own moves (default 5M). A learner that falls behind (dies earlier, fewer moves per game) is seated more often via balance_weights().',
    'Mixed tables: seats filled by the League with shares latest=0.7 (learners), past=0.1 (frozen snapshots of any learner), bot=0.2 (5 bots: heuristic_plus, tit_for_tat, bully, kingslayer, survivor).',
    'Seat tags ON: every agent sees which algorithm/bot occupies each seat, plus a frozen bit.',
    'Snapshots: each learner is frozen into the shared pool every snapshot_every=250k moves (max_snapshots=30 total, ~10 per learner).',
    'Evaluation: every eval_every=1M moves (mean moves), each learner is evaluated vs 3 random players (eval_games=200) AND at a mixed learners+bots table (mixed_games=600) for place, aim matrix, grudge, retaliation.',
    'Two co-training conditions defined:',
]
for c in cotrain_design:
    doc.add_paragraph(c, style='List Bullet')

add_table(doc,
    ['Condition', 'PPO init_from', 'DQN init_from', 'NFSP init_from', 'Purpose'],
    [
        ['Balanced', 'lap1-ppo148-s1 @ 8M', 'lap1-dqn-default-s1-30m @ 8M', 'lap1-nfsp-s1 @ 8M', 'Four agents of similar strength; baseline emergent behaviour'],
        ['One-strong-player', 'lap1-ppo-v3-s2 @ 10M (strong)', 'lap1-dqn-default-s1-30m @ 8M', 'lap1-nfsp-s1 @ 8M', 'Strong frozen PPO + three learners; test ganging up / settling for 2nd'],
    ]
)

doc.add_paragraph(
    'Each condition runs on 2 seeds (matching PPO base-s1/base-s2). Three laptops run in parallel: '
    'one condition per laptop, or one condition across multiple laptops for more seeds.'
)

doc.add_heading('7.2  Evaluation Protocol', level=2)
doc.add_paragraph(
    'Post-co-training evaluation uses two tools:'
)

doc.add_heading('7.2.1  marl.evaluate — Frozen Tournaments', level=3)
doc.add_paragraph(
    'Loads checkpoints, seats them in round-robin tournaments with seat rotation, computes '
    'openskill (Plackett-Luce) ratings, and runs behavior.py summaries. Outputs:'
)
eval_items = [
    'Rating table with μ ± σ for each agent.',
    'Win rate and mean place vs random and heuristic bots.',
    'Behaviour metrics: self-shot curve, leader/weakest targeting, retaliation, grudge, who-targets-whom matrix.',
    'Cross-algorithm comparison: does PPO target DQN? Does NFSP retaliate against Bully?',
]
for e in eval_items:
    doc.add_paragraph(e, style='List Bullet')

doc.add_heading('7.2.2  marl.bot_eval — Behaviour Against Rule Bots', level=3)
doc.add_paragraph(
    'Plays each candidate in one seat against 3 bots (drawn from training bots or held-out bots), '
    'same tables for all candidates. Measures:'
)
bot_eval_items = [
    'Mean place, win rate, leader/weakest targeting vs each bot kind.',
    'Aim ratio: share of shots at a bot kind / that kind\'s share of seats (1 = chance).',
    'Grudge: when one seat of that kind has shot the candidate most this game, how often it shoots back.',
    'Retaliation: when exactly one seat (of that kind) shot the candidate since last turn, how often the candidate shoots that seat first.',
    'Tag ablation: --hide-tags name (bots show frozen bit only) / --hide-tags all (bots show nothing) — tests whether replies are to behaviour or to the tag.',
    'Held-out bots (grudger, opportunist, heuristic) never seen in training, always untagged: carry-over to them proves behaviour-based learning.',
]
for e in bot_eval_items:
    doc.add_paragraph(e, style='List Bullet')

doc.add_heading('7.3  Expected Results Structure', level=2)
doc.add_paragraph(
    'The final write-up for Sprint 3 should contain the following (headings only here):'
)

results_structure = [
    ('7.3.1  Algorithm Ratings (Post Co-Training)',
     'Plackett-Luce ratings for PPO, DQN, NFSP from frozen tournaments. '
     'Compare balanced vs one-strong-player conditions. '
     'Include seed-to-seed variance.'),
    ('7.3.2  Behaviour Profiles Per Algorithm',
     'Self-shot curve by p_live bin; leader/weakest targeting ratios; retaliation and grudge ratios; '
     'item use per 100 moves. Side-by-side with pre-co-training baselines.'),
    ('7.3.3  Emergent Targeting Dynamics',
     'Who-targets-whom matrix over training time (from co-training logs). '
     'Heatmaps: shots, jams, steals by algorithm pair. '
     'Does the strong player get targeted more in the one-strong-player condition? '
     'Do learners form transient alliances?'),
    ('7.3.4  Tag Ablation Results',
     'Comparison of --hide-tags none / name / all from bot_eval. '
     'If behaviour degrades when tags are hidden, agents rely on tags not behaviour. '
     'Held-out bot performance shows generalisation.'),
    ('7.3.5  Training Health',
     'Policy/value loss, entropy, q_mean, reservoir fill fraction, moves/sec per learner. '
     'Did any learner collapse (entropy → 0)? Did reservoir wrap?'),
    ('7.3.6  Comparison to Sprint 2 Baselines',
     'Did co-training improve or hurt each algorithm vs its self-play checkpoint? '
     'Mean place vs random/heuristic before and after.'),
    ('7.3.7  Rainbow Integration (if built)',
     'Rating and behaviour of Rainbow vs PPO/DQN/NFSP. '
     'Which upgrades were kept?'),
]
for heading, desc in results_structure:
    doc.add_heading(heading, level=3)
    doc.add_paragraph(desc)

doc.add_page_break()

# ═══════════════════════════════════════════════════════════════════════════
# APPENDIX: CONFIG FILES REFERENCE
# ═══════════════════════════════════════════════════════════════════════════
doc.add_heading('Appendix A  Configuration Files Reference', level=1)

doc.add_heading('A.1  configs/selfplay_ppo.toml', level=2)
add_code_block(doc, '''[run]
algo = "ppo"
laptop = "lap1"
seed = 0
total_moves = 20_000_000
threads = 2
store = "runs"
checkpoint_every = 1_000_000
eval_every = 250_000
eval_games = 400
wandb = false
wandb_project = "buckshot-marl"

[env]
n_players = 4
n_games = 64
max_steps = 500

[league]
latest = 0.5
past = 0.4
bot = 0.1
bots = ["heuristic"]
snapshot_every = 250_000
max_snapshots = 20

[ppo]
hidden = [256, 256]
lr = 3e-4
gamma = 0.99
gae_lambda = 0.95
clip = 0.2
epochs = 4
minibatch = 1024
rollout = 8192
vf_coef = 0.5
ent_coef = 0.01
max_grad_norm = 0.5''')

doc.add_heading('A.2  configs/selfplay_dqn.toml', level=2)
add_code_block(doc, '''[run]
algo = "dqn"
laptop = "lap1"
seed = 1
total_moves = 30_000_000
threads = 2
store = "runs"
checkpoint_every = 1_000_000
eval_every = 250_000
eval_games = 400
wandb = false
wandb_project = "buckshot-marl"

[env]
n_players = 4
n_games = 64
max_steps = 500

[league]
latest = 0.5
past = 0.4
bot = 0.1
bots = ["heuristic"]
snapshot_every = 250_000
max_snapshots = 20

[dqn]
hidden = [256, 256]
lr = 1e-4
gamma = 0.99
buffer = 200_000
batch = 256
warmup = 20_000
train_every = 64
learn_every = 4_096
target_every = 2_000
eps_start = 1.0
eps_end = 0.05
eps_moves = 1_000_000
max_grad_norm = 10.0''')

doc.add_heading('A.3  configs/selfplay_nfsp.toml', level=2)
add_code_block(doc, '''[run]
algo = "nfsp"
laptop = "lap1"
seed = 1
total_moves = 30_000_000
threads = 2
store = "runs"
checkpoint_every = 1_000_000
eval_every = 250_000
eval_games = 400
wandb = false
wandb_project = "buckshot-marl"

[env]
n_players = 4
n_games = 64
max_steps = 500

[league]
latest = 0.5
past = 0.4
bot = 0.1
bots = ["heuristic"]
snapshot_every = 250_000
max_snapshots = 20

[nfsp]
hidden = [256, 256]
lr = 1e-4
gamma = 0.99
buffer = 200_000
batch = 256
warmup = 20_000
train_every = 64
learn_every = 4_096
target_every = 2_000
eps_start = 1.0
eps_end = 0.05
eps_moves = 1_000_000
max_grad_norm = 10.0

eta = 0.1
eval_mode = "sample"
reservoir = 1_000_000
avg_batch = 256
avg_lr = 1e-4
avg_warmup = 2_000
avg_max_grad_norm = 10.0''')

doc.add_heading('A.4  configs/cotrain_balanced.toml', level=2)
add_code_block(doc, '''[run]
laptop = "lap1"
seed = 1
moves_per_learner = 5_000_000
threads = 4
store = "runs"
checkpoint_every = 1_000_000
eval_every = 1_000_000
eval_games = 200
mixed_games = 600
wandb = false
wandb_project = "buckshot-marl"

[env]
n_players = 4
n_games = 128
max_steps = 500

[league]
latest = 0.7
past = 0.1
bot = 0.2
bots = ["heuristic_plus", "tit_for_tat", "bully", "kingslayer", "survivor"]
snapshot_every = 250_000
max_snapshots = 30
balance_chunk = 200_000

[[learner]]
name = "ppo"
algo = "ppo"
init_from = "runs/lap1-ppo148-s1/ckpt/ppo-self-8000033"

[[learner]]
name = "dqn"
algo = "dqn"
init_from = "runs/lap1-dqn-default-s1-30m/ckpt/dqn-self-8000006"
eps_start = 0.05

[[learner]]
name = "nfsp"
algo = "nfsp"
init_from = "runs/lap1-nfsp-s1/ckpt/nfsp-self-8000009"
eps_start = 0.05

[ppo]  # starting points, not answers
hidden = [256, 256]
lr = 3e-4
gamma = 0.99
gae_lambda = 0.95
clip = 0.2
epochs = 4
minibatch = 1024
rollout = 8192
vf_coef = 0.5
ent_coef = 0.01
max_grad_norm = 0.5

[dqn]
hidden = [256, 256]
lr = 1e-4
gamma = 0.99
buffer = 200_000
batch = 256
warmup = 20_000
train_every = 64
learn_every = 4_096
target_every = 2_000
eps_start = 1.0
eps_end = 0.05
eps_moves = 1_000_000
max_grad_norm = 10.0

[nfsp]
hidden = [256, 256]
lr = 1e-4
gamma = 0.99
buffer = 200_000
batch = 256
warmup = 20_000
train_every = 64
learn_every = 4_096
target_every = 2_000
eps_start = 1.0
eps_end = 0.05
eps_moves = 1_000_000
max_grad_norm = 10.0
eta = 0.1
eval_mode = "sample"
reservoir = 1_000_000
avg_batch = 256
avg_lr = 1e-4
avg_warmup = 2_000
avg_max_grad_norm = 10.0''')

doc.add_heading('A.5  TAG_NAMES (marl/policies/nets.py)', level=2)
add_code_block(doc, '''TAG_NAMES = [
    "ppo",           # 0
    "dqn",           # 1
    "nfsp",          # 2
    "rainbow",       # 3
    "random",        # 4
    "heuristic",     # 5  (shared by HeuristicPolicy and HeuristicPlusPolicy)
    "tit_for_tat",   # 6
    "spare2",        # 7  (reserved for future agents)
]
# Each other seat gets 9 numbers: 8 one-hot + 1 frozen bit = 27 total''')

# ── Save ───────────────────────────────────────────────────────────────────
output_path = 'docs/report.docx'
doc.save(output_path)
print(f'Report saved to {output_path}')