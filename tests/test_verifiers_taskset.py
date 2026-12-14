import asyncio
import itertools
from contextlib import asynccontextmanager

import pytest

vf = pytest.importorskip("verifiers.v1")

from outbreak.llm.session import PathogenSession  # noqa: E402
from outbreak.seeds import load_seeds  # noqa: E402
from outbreak_pathogen import OutbreakConfig, OutbreakEnv, OutbreakTaskset  # noqa: E402


def tasks(n=4, **config):
    return list(itertools.islice(OutbreakTaskset(OutbreakConfig(**config)).load(), n))


def test_verifiers_finds_the_taskset_and_env():
    module = vf.import_taskset("outbreak-pathogen")
    assert module.OutbreakTaskset is OutbreakTaskset and "OutbreakEnv" in module.__all__


def test_tasks_cover_seeds_and_levels_in_order():
    loaded = tasks(4, levels=[0, 5])
    seeds = load_seeds()["train"]
    assert [(t.data.map_seed, t.data.level) for t in loaded] == [
        (seeds[0], 0), (seeds[0], 5), (seeds[1], 0), (seeds[1], 5),
    ]


def test_eval_split_uses_held_out_seeds():
    loaded = tasks(3, split="eval")
    assert [t.data.map_seed for t in loaded] == load_seeds()["eval"][:3]


def test_prompts_do_not_reveal_seed_or_difficulty():
    task = tasks(1, levels=[7])[0]
    data = task.data
    assert "choose_start" in data.system_prompt and '{"tool"' in data.system_prompt
    for text in (data.system_prompt, data.prompt, data.name):
        assert "level" not in text.lower() and "seed" not in text.lower()
    assert data.name == "outbreak#0"
    later = tasks(4, levels=[7, 8])[3].data
    assert later.name == "outbreak#3" and later.level == 8


def test_full_mode_prompt_has_no_inspection_tools():
    data = tasks(1, mode="full")[0].data
    assert "inspect_region" not in data.system_prompt and data.mode == "full"


def test_bad_config_is_rejected():
    with pytest.raises(Exception):
        OutbreakConfig(levels=[12])
    with pytest.raises(Exception):
        OutbreakConfig(levels=[])
    with pytest.raises(Exception):
        OutbreakConfig(mode="sideways")


class FakeSegment:
    def __init__(self, reply, terminated=False):
        self.last_reply = reply
        self.terminated = terminated


class FakeTrace:
    def __init__(self):
        self.rewards = {}
        self.metrics = {}
        self.info = {}

    def record_reward(self, name, value, weight=1.0):
        self.rewards[name] = (value, weight)

    def record_metrics(self, values):
        self.metrics.update(values)


class FakeInteraction:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.sent = []
        self.trace = FakeTrace()

    async def turn(self, message=None):
        self.sent.append(message)
        reply = next(self.replies, None)
        if reply is None:
            return FakeSegment("", terminated=True)
        return FakeSegment(reply)


class FakeAgents:
    def __init__(self, replies):
        self.interaction_obj = FakeInteraction(replies)
        self.player = self

    @asynccontextmanager
    async def interaction(self, task):
        yield self.interaction_obj


def run_env(task, replies):
    agents = FakeAgents(replies)
    env = OutbreakEnv.__new__(OutbreakEnv)
    asyncio.run(env.run(task, agents))
    return agents.interaction_obj


START = '{"tool": "choose_start", "args": {"region_id": 0}}'
END = '{"tool": "end_turn"}'


def test_env_plays_a_game_and_records_the_outcome():
    task = tasks(1)[0]
    interaction = run_env(task, itertools.chain([START], itertools.repeat(END)))
    trace = interaction.trace
    info = trace.info["outbreak"]
    assert info["status"] not in ("running", "not_started") and not info["truncated"]
    assert trace.rewards["win"] == (0.0, 1.0) and trace.metrics["won"] == 0.0
    assert trace.metrics["turns"] >= 1 and trace.metrics["no_action_replies"] == 0.0
    assert interaction.sent[0] is None and "Outbreak started" in interaction.sent[1]
    rebuilt = PathogenSession.from_record(info["record"])
    assert rebuilt.status == info["status"]


def test_env_stops_at_the_reply_limit():
    task = tasks(1, max_replies=3)[0]
    interaction = run_env(task, itertools.chain([START], itertools.repeat('{"tool": "trait_shop"}')))
    trace = interaction.trace
    assert trace.metrics["replies"] == 3.0 and trace.metrics["truncated"] == 1.0
    assert trace.info["outbreak"]["status"] == "running" and trace.rewards["win"][0] == 0.0


def test_env_handles_a_model_that_stops_talking():
    task = tasks(1)[0]
    interaction = run_env(task, [START, END])
    assert interaction.trace.metrics["truncated"] == 1.0
    assert interaction.trace.metrics["turns"] == 1.0


def test_env_counts_text_only_replies_as_passes():
    task = tasks(1)[0]
    interaction = run_env(task, itertools.repeat("I refuse to take part."))
    metrics = interaction.trace.metrics
    assert metrics["no_action_replies"] == metrics["turns"] and metrics["truncated"] == 0.0


def test_env_reward_matches_the_session_on_a_win(monkeypatch):
    task = tasks(1)[0]
    import outbreak_pathogen.taskset as module

    original = module.session_for

    def rigged(data):
        session = original(data)
        session.call("choose_start", {"region_id": 0})
        for r in session.game.world.regions:
            r.healthy, r.infected, r.dead = 0, 0, r.population
        return session

    monkeypatch.setattr(module, "session_for", rigged)
    interaction = run_env(task, [END])
    value, weight = interaction.trace.rewards["win"]
    assert 0.9 < value <= 1.0 and weight == 1.0 and interaction.trace.metrics["won"] == 1.0
