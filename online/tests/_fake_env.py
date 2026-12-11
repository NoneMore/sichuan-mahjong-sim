"""Deterministic fake environment helpers shared by execution tests."""

from __future__ import annotations

from dataclasses import dataclass, field


class FakeDecision:
    def __init__(self, *, handle, seed, index, actor_seat, stage, candidate_count):
        self.handle = handle
        self.seed = seed
        self.index = index
        self.actor_seat = actor_seat
        self.stage = stage
        self.candidate_count = candidate_count

    @property
    def decision_id(self) -> int:
        # Deliberately per-handle: concurrent handles reuse the same ids.
        return (1 << 32) | (self.index + 1)

    @property
    def tag(self) -> tuple[int, int, int]:
        return (self.handle, self.seed, self.index)


class FakeTerminal:
    def __init__(self, *, seed, decisions):
        self.seed = seed
        self.decisions = decisions
        self.scores = (1, -1, 0, 0)
        self.winners = (True, False, False, False)
        self.end_reason = "wall_exhausted"


@dataclass
class Script:
    """One game's pending decisions as (actor_seat, stage, candidate_count)."""

    seed: int
    decisions: list[tuple[int, int, int]]
    teacher_choice: int | None = None
    fail_on_step: int | None = None
    fail_message: str = "synthetic step failure"


class FakeEnv:
    def __init__(self, env_log, scripts, handle):
        self.log = env_log
        self.handle = handle
        self.scripts = {item.seed: item for item in scripts}
        self.script = None
        self.index = 0
        self.seed = None

    def reset(self, seed):
        self.log.events.append(("reset", seed))
        self.seed = seed
        self.script = self.scripts[seed]
        self.index = 0
        return self._decision()

    def _decision(self):
        actor, stage, count = self.script.decisions[self.index]
        return FakeDecision(
            handle=self.handle,
            seed=self.seed,
            index=self.index,
            actor_seat=actor,
            stage=stage,
            candidate_count=count,
        )

    def teacher_index(self, cache=None):
        self.log.cache_ids.append(id(cache))
        decision = self._decision()
        if decision.candidate_count == 1:
            raise AssertionError("forced teacher decision must bypass the teacher")
        if self.script.teacher_choice is None:
            return decision.candidate_count - 1
        return self.script.teacher_choice

    def step(self, decision_id, candidate_index):
        decision = self._decision()
        assert decision_id == decision.decision_id
        assert 0 <= candidate_index < decision.candidate_count
        if self.script.fail_on_step == self.index:
            raise ValueError(self.script.fail_message)
        self.log.steps.append((self.seed, self.index, candidate_index))
        self.index += 1
        if self.index >= len(self.script.decisions):
            self.log.events.append(("terminal", self.seed))
            return FakeTerminal(seed=self.seed, decisions=self.index)
        return self._decision()


@dataclass
class EnvLog:
    events: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    cache_ids: list = field(default_factory=list)
    envs: int = 0
    active: int = 0
    max_active: int = 0


def make_env_factory(log: EnvLog, scripts):
    def factory(*, decision_limit):
        del decision_limit
        log.envs += 1
        env = FakeEnv(log, scripts, log.envs)

        original_reset = env.reset
        original_step = env.step

        def reset(seed):
            log.active += 1
            log.max_active = max(log.max_active, log.active)
            return original_reset(seed)

        def step(decision_id, candidate_index):
            outcome = original_step(decision_id, candidate_index)
            if isinstance(outcome, FakeTerminal):
                log.active -= 1
            return outcome

        env.reset = reset
        env.step = step
        return env

    return factory


def script(seed, decisions, **kwargs):
    return Script(seed=seed, decisions=decisions, **kwargs)
