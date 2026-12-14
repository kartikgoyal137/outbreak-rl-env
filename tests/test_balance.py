import pytest

from outbreak.metrics import sweep

pytestmark = pytest.mark.slow

LEVELS = list(range(10))
SEEDS = list(range(1000, 1020))
WORKERS = 16


def _by_level(stats):
    return {level: [s for s in stats if s.level == level] for level in LEVELS}


def _wins(group):
    return sum(s.status == "won" for s in group)


@pytest.fixture(scope="module")
def random_games():
    return _by_level(sweep("random", LEVELS, SEEDS, workers=WORKERS))


@pytest.fixture(scope="module")
def pass_games():
    return _by_level(sweep("pass", LEVELS, SEEDS, workers=WORKERS))


@pytest.fixture(scope="module")
def script_games():
    return _by_level(sweep("script", LEVELS, SEEDS, workers=WORKERS))


@pytest.fixture(scope="module")
def search_games():
    return _by_level(sweep("search", LEVELS, SEEDS, workers=WORKERS))


def test_random_bot_loses(random_games):
    assert all(_wins(random_games[level]) <= 2 for level in LEVELS)


def test_pass_bot_never_wins(pass_games):
    assert all(_wins(pass_games[level]) == 0 for level in LEVELS)


def test_script_fails_beyond_lowest_levels(script_games):
    assert all(_wins(script_games[level]) <= 2 for level in range(3, 10))


def test_search_wins_everywhere(search_games):
    assert all(_wins(search_games[level]) >= 11 for level in LEVELS)


def test_levels_get_harder(search_games, script_games):
    assert _wins(search_games[9]) < _wins(search_games[0])
    script = [_wins(script_games[level]) for level in LEVELS]
    assert all(later <= earlier + 2 for earlier, later in zip(script, script[1:]))


def test_detection_beats_silent_spread(script_games):
    early = [
        s for s in script_games[0]
        if s.detected_turn is not None
        and (s.all_infected_turn is None or s.detected_turn < s.all_infected_turn)
    ]
    assert len(early) >= 14


def test_games_are_not_decided_by_the_clock(search_games):
    assert all(
        sum(s.status == "lost_timeout" for s in search_games[level]) <= 4 for level in LEVELS
    )


def test_winning_builds_differ(search_games):
    pooled = []
    for level in (0, 5, 9):
        wins = [s.bought for s in search_games[level] if s.status == "won"]
        assert len(set(wins)) >= 3
        pooled += wins
    optional = {t for build in pooled for t in build if not t.startswith(("severity", "lethality"))}
    assert not any(all(t in build for build in pooled) for t in optional)
