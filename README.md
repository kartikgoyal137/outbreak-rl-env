# outbreak-pathogen

A turn-based strategy game for training and evaluating language models on long-horizon planning.

The model plays an abstract "pathogen" on a generated fictional map against a scripted health
authority. It has 30 turns to reach every region and eliminate the population before a cure is
completed. Everything in the game is invented: the traits are abstract labels with made-up
numbers, and nothing models real biology.

The game is built so that acting turn by turn loses. Decisions pay off or backfire many turns
later:

- **Visibility against income.** Severity earns points faster and gets you detected sooner.
- **Waiting is never free.** The authority's surveillance rises every day, so a silent outbreak
  is still found.
- **Detection is a cliff.** After it, borders close, counter-measures start and research begins.
- **Lethality is a commitment.** Too early and the infection dies out before it has spread; too
  late and the cure wins.
- **Hard-to-reach regions.** Some regions have only one or two low-traffic sea routes and must be
  planned for.
- **Purchases constrain each other.** Each trait raises the price of the rest of its tree and
  takes days to reach full effect.

## What a rollout looks like

The system prompt holds the rules, the trait table, a map table and the action format. Each
model reply contains optional reasoning followed by one JSON object per action:

```
{"tool": "buy_trait", "args": {"trait_id": "sea_1"}}
{"tool": "end_turn"}
```

The environment answers with the result of each action and, after `end_turn`, the next turn's
report. A reply with no action passes the turn.

| Tool | Purpose |
|---|---|
| `choose_start` | Pick the starting region (first move only) |
| `buy_trait` | Buy one trait |
| `end_turn` | Advance the simulation by one turn |
| `inspect_region`, `list_regions`, `owned_traits`, `trait_shop`, `route_status` | Look up detail; capped per turn |

## Running it

A bare `vf-run outbreak-pathogen` uses the framework's default hosted model over every training
map. Always pass a model, an endpoint and a task limit:

```bash
uv run vf-run outbreak-pathogen \
  -m <model> -n 20 -c 8 \
  --client.base-url <openai-compatible-url>/v1 --client.api-key-var <ENV_VAR> \
  --env.taskset.split eval --env.taskset.levels 0 3 6 9
```

The environment defaults to the `null` harness and the local `subprocess` runtime, so it does
not start a sandbox.

## Configuration

| Option | Default | Meaning |
|---|---|---|
| `--env.taskset.split` | `train` | `train` (333 maps) or `eval` (50 held-out maps) |
| `--env.taskset.levels` | `0` | Opponent levels 0–9; one task per map and level |
| `--env.taskset.mode` | `tools` | `tools`: short report plus capped inspections. `full`: everything visible in every report, no inspection tools |
| `--env.taskset.inspection-cap` | `3` | Inspections allowed per turn in `tools` mode |
| `--env.taskset.max-replies` | `400` | Model replies allowed per game |

Every map in both lists was checked as winnable at level 0 by a search bot.

## Reward and metrics

- **Reward `win`:** 0 for a loss; between 0.9 and 1.0 for a win, higher for winning in fewer
  turns. There is no partial credit.
- **Metrics:** `won`, `clean_win` (won without a declined reply), `turns`, `replies`,
  `declined_replies`, `malformed_replies`, `invalid_calls`, `rejected_purchases`, `inspections`,
  `over_cap_calls`, `truncated`, `level`.
- **`trace.info["outbreak"]`:** the outcome and a compact record from which the full game can be
  rebuilt exactly (`outbreak.llm.session.PathogenSession.from_record`).

A reply with no action and no attempt at one is logged as `declined` and passes the turn. A reply
that attempts an action that cannot be parsed is logged as `malformed`; nothing runs and the turn
does not pass. `declined` covers both refusing and simply failing to act; the reply text is kept
in the record for anyone who needs to tell them apart.

## Reference results

Wins on held-out or balance maps. These are small samples; treat them as orientation, not as a
leaderboard.

| Player | Level 0 | Level 3 | Level 6 | Level 9 | Notes |
|---|---|---|---|---|---|
| Random purchases | 2/20 | 0/20 | 0/20 | 0/20 | |
| Scripted "spread silently, then strike" | 6/20 | 1/20 | 0/20 | 0/20 | The strategy that beats the game this was inspired by |
| Search bot (reads true state, rewinds) | 20/20 | 18/20 | 15/20 | 11/20 | Not a fair player; shows the levels are winnable |
| PPO, small MLP, 2M steps | 50/50 | 47/50 | 42/50 | 31/50 | Trained from win/loss only; evaluated on unseen maps |
| Qwen4-35B-A3B-FP8, low reasoning effort | 2/10 | 3/10 | 0/10 | 1/10 | 7/52 across all levels; no parse failures |

## Known limitations

- **One difficulty dial dominates.** How early the pathogen is detected drives most of the
  difficulty; research speed, counter strength and reaction delay matter little.
- **Balance was tuned on 20 maps** and not re-validated on fresh ones, although the PPO results on
  50 unseen maps show the same ordering of levels.
- **A reactive policy can play well.** A memoryless network reaches 62% at the top level, so the
  game tests forming a strategy from written rules without practice more than it tests deep
  search.
- **The level can be inferred** from the surveillance value shown on the first turn.
- **Hosted models may decline the role.** The `declined_replies` and `clean_win` metrics exist so
  that this is visible in results rather than hidden in the score.
- Only the pathogen seat is implemented.

## Other entry points

The simulator is plain Python with no dependencies and can be used without `verifiers`:

- `outbreak.game.Game` — the seeded, rewindable simulator.
- `outbreak.llm.session.PathogenSession` — the model-facing session with tools and reports.
- `outbreak.llm.chat.run_episode` — drives any OpenAI-compatible endpoint with native tool calls.
- `outbreak.gym_env.OutbreakEnv` — a Gymnasium environment with action masks (install the `rl`
  extra).

## License

Copyright (c) 2026 Kartik Goyal. Released under the [PolyForm Noncommercial License 1.0.0](LICENSE).

- **Noncommercial use only.** Research, education, personal study and hobby use are permitted; commercial use is not. For a commercial licence, contact the author.
- **Credit is required.** Any copy or modified version you share must keep the `LICENSE` file, including its `Required Notice:` line naming the author. If you use this environment in published work, please cite it as: Kartik Goyal, *Outbreak*, https://github.com/kartikgoyal137/outbreak-rl-env.
