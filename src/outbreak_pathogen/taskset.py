from collections.abc import Iterator
from typing import Literal

from pydantic import Field, field_validator

import verifiers.v1 as vf
from outbreak.llm.chat import FIRST_USER_MESSAGE
from outbreak.llm.protocol import step_text, text_opening
from outbreak.llm.session import PathogenSession
from outbreak.seeds import load_seeds


class OutbreakData(vf.TaskData):
    map_seed: int
    level: int
    mode: str
    inspection_cap: int
    max_replies: int


class OutbreakConfig(vf.TasksetConfig):
    split: Literal["train", "eval"] = "train"
    levels: list[int] = Field(default_factory=lambda: [0])
    mode: Literal["tools", "full"] = "tools"
    inspection_cap: int = 3
    max_replies: int = 400

    @field_validator("levels")
    @classmethod
    def _levels_in_range(cls, value: list[int]) -> list[int]:
        if not value or any(not 0 <= level <= 9 for level in value):
            raise ValueError("levels must be a non-empty list of integers from 0 to 9")
        return value

    @field_validator("inspection_cap")
    @classmethod
    def _not_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("must not be negative")
        return value

    @field_validator("max_replies")
    @classmethod
    def _at_least_one(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be at least 1")
        return value


class OutbreakTask(vf.Task[OutbreakData, vf.State, vf.TaskConfig]):
    pass


class OutbreakEnvConfig(vf.EnvConfig):
    player: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"}, runtime={"type": "subprocess"})


def session_for(data: OutbreakData) -> PathogenSession:
    return PathogenSession(
        data.map_seed,
        data.level,
        mode=data.mode,
        inspection_cap=data.inspection_cap,
    )


def record_outcome(trace, session: PathogenSession, replies: int, truncated: bool) -> None:
    won = session.status == "won"
    counts = session.counts()
    trace.record_reward("win", session.reward(), 1.0)
    trace.record_metrics(
        {
            "won": float(won),
            "turns": float(session.turn),
            "replies": float(replies),
            "no_action_replies": float(session.no_action_count),
            "declined_replies": float(counts["declined"]),
            "malformed_replies": float(counts["malformed"]),
            "invalid_calls": float(counts["invalid_calls"]),
            "rejected_purchases": float(counts["rejected_purchases"]),
            "inspections": float(counts["inspections"]),
            "over_cap_calls": float(counts["over_cap_calls"]),
            "clean_win": float(won and counts["declined"] == 0),
            "truncated": float(truncated),
            "level": float(session.level),
        }
    )
    trace.info["outbreak"] = {
        "status": session.status,
        "level": session.level,
        "map_seed": session.map_seed,
        "mode": session.mode,
        "truncated": truncated,
        "record": session.record(),
    }


class OutbreakEnv(vf.Env[OutbreakEnvConfig]):
    async def run(self, task, agents):
        data = task.data
        session = session_for(data)
        replies = 0
        async with agents.player.interaction(task) as interaction:
            segment = await interaction.turn()
            while not segment.terminated:
                report = step_text(session, segment.last_reply)
                replies += 1
                if session.done or replies >= data.max_replies:
                    break
                segment = await interaction.turn(report)
        record_outcome(interaction.trace, session, replies, truncated=not session.done)


class OutbreakTaskset(vf.Taskset[OutbreakTask, OutbreakConfig]):
    def load(self) -> Iterator[OutbreakTask]:
        config = self.config
        seeds = load_seeds()[config.split]
        index = 0
        for map_seed in seeds:
            for level in config.levels:
                data = OutbreakData(
                    name=f"outbreak#{index}",
                    prompt=FIRST_USER_MESSAGE,
                    system_prompt="",
                    map_seed=map_seed,
                    level=level,
                    mode=config.mode,
                    inspection_cap=config.inspection_cap,
                    max_replies=config.max_replies,
                )
                data = data.model_copy(update={"system_prompt": text_opening(session_for(data))})
                yield OutbreakTask(data, config.task)
                index += 1
