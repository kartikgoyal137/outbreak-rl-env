import pytest

gymnasium = pytest.importorskip("gymnasium")
np = pytest.importorskip("numpy")

from conftest import world_fingerprint  # noqa: E402
from gymnasium.utils.env_checker import check_env  # noqa: E402
from outbreak.game import Game  # noqa: E402
from outbreak.gym_env import END_TURN, TRAIT_ORDER, OutbreakEnv  # noqa: E402
from outbreak.model import Status  # noqa: E402


def test_passes_gymnasium_checker():
    check_env(OutbreakEnv(level=0, seeds=[1, 2, 3]), skip_render_check=True)


def test_first_step_must_choose_a_region():
    env = OutbreakEnv(seeds=[1])
    env.reset(seed=0)
    m = env.action_masks()
    assert m.shape == (67,) and m.dtype == bool
    assert m[:40].sum() == len(Game.preview(1, 0).regions) and not m[40:].any()


def test_masks_match_the_shop():
    env = OutbreakEnv(seeds=[1])
    env.reset(seed=0)
    env.step(0)
    m = env.action_masks()
    assert not m[:40].any() and m[END_TURN]
    assert [TRAIT_ORDER[i] for i in range(26) if m[40 + i]] == [t for t, _, ok in env.game.shop() if ok]


def test_buying_does_not_end_the_turn():
    env = OutbreakEnv(seeds=[1])
    env.reset(seed=0)
    env.step(0)
    action = int(np.flatnonzero(env.action_masks()[40:66])[0]) + 40
    env.step(action)
    assert env.game.world.turn == 0 and env.game.world.pathogen.owns(TRAIT_ORDER[action - 40])
    env.step(END_TURN)
    assert env.game.world.turn == 1


def test_illegal_action_is_a_no_op():
    env = OutbreakEnv(seeds=[1])
    env.reset(seed=0)
    env.step(0)
    before = world_fingerprint(env.game.world)
    _, r, term, _, info = env.step(5)
    assert info["illegal"] and r == 0 and not term
    assert world_fingerprint(env.game.world) == before


def test_ten_illegal_actions_end_the_turn():
    env = OutbreakEnv(seeds=[1])
    env.reset(seed=0)
    env.step(0)
    for _ in range(10):
        env.step(5)
    assert env.game.world.turn == 1


def test_ten_illegal_start_actions_pick_a_region():
    env = OutbreakEnv(seeds=[1])
    env.reset(seed=0)
    for _ in range(10):
        env.step(END_TURN)
    assert env.game is not None and env.game.world.pathogen.start_region == 0


def test_random_masked_episode_terminates_with_terminal_reward_only():
    env = OutbreakEnv(seeds=[1, 2])
    obs, _ = env.reset(seed=0)
    rng = np.random.default_rng(0)
    rewards = []
    while True:
        obs, r, term, trunc, info = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
        rewards.append(r)
        assert env.observation_space.contains(obs) and not trunc
        if term:
            break
    assert all(x == 0 for x in rewards[:-1])
    assert info["status"] in {s.value for s in Status} and info["map_seed"] in (1, 2)
    assert (rewards[-1] > 0) == (info["status"] == "won")


def test_win_reward_is_higher_for_faster_wins():
    env = OutbreakEnv(seeds=[1])
    env.reset(seed=0)
    env.step(0)
    for r in env.game.world.regions:
        r.healthy, r.infected, r.dead = 0, 0, r.population
    _, reward, term, _, info = env.step(END_TURN)
    assert term and info["status"] == "won" and 0.9 < reward <= 1.0


def test_step_after_end_raises():
    env = OutbreakEnv(seeds=[1])
    env.reset(seed=0)
    env.step(0)
    env.game.world.status = Status.LOST_CURE
    _, reward, term, _, _ = env.step(END_TURN)
    assert term and reward == 0
    with pytest.raises(RuntimeError):
        env.step(END_TURN)


def test_bad_level():
    with pytest.raises(ValueError):
        OutbreakEnv(level=12, seeds=[1])
    env = OutbreakEnv(seeds=[1])
    with pytest.raises(ValueError):
        env.reset(options={"level": -1})
    with pytest.raises(ValueError):
        env.set_level(10)


def test_empty_seed_list_is_rejected():
    with pytest.raises(ValueError):
        OutbreakEnv(seeds=[])


def test_options_choose_map_and_level():
    env = OutbreakEnv(seeds=[1, 2, 3])
    env.reset(seed=0, options={"map_seed": 77, "level": 4})
    env.step(0)
    assert env.game.world.seed == 77 and env.game.world.level == 4


def test_same_seed_same_episode():
    def run():
        env = OutbreakEnv(seeds=[1, 2, 3])
        env.reset(seed=7)
        env.step(0)
        return [env.step(END_TURN)[0].tobytes() for _ in range(5)]

    assert run() == run()
