import pytest

from outbreak.seeds import find_winnable_seeds, load_seeds


def test_lists_are_disjoint_sorted_and_big_enough():
    s = load_seeds()
    assert not set(s["train"]) & set(s["eval"])
    assert len(s["eval"]) == 50 and len(s["train"]) >= 150
    assert s["train"] == sorted(s["train"]) and s["eval"] == sorted(s["eval"])
    assert not set(range(1000, 1020)) & (set(s["train"]) | set(s["eval"]))


def test_missing_file_message(monkeypatch, tmp_path):
    monkeypatch.setattr("outbreak.seeds.SEED_FILE", tmp_path / "none.json")
    with pytest.raises(FileNotFoundError, match="python -m outbreak seeds"):
        load_seeds()


def test_write_seed_file_splits_train_and_eval(tmp_path):
    from outbreak.seeds import write_seed_file

    target = tmp_path / "s.json"
    write_seed_file(list(range(10)), eval_count=3, path=target)
    import json

    data = json.loads(target.read_text())
    assert data == {"train": [0, 1, 2, 3, 4, 5, 6], "eval": [7, 8, 9]}


def test_write_seed_file_rejects_too_few_seeds(tmp_path):
    from outbreak.seeds import write_seed_file

    with pytest.raises(ValueError):
        write_seed_file([1, 2], eval_count=3, path=tmp_path / "s.json")


@pytest.mark.slow
def test_listed_seeds_are_winnable():
    s = load_seeds()
    sample = s["train"][:3] + s["eval"][:2]
    assert find_winnable_seeds(sample, workers=5) == sample
