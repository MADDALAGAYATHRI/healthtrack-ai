import sqlite3

import pytest

from healthtrack.ml.model import Prediction
from healthtrack.storage import ResultStore

PREDS = [Prediction("Influenza", 0.9), Prediction("Common Cold", 0.07)]


@pytest.fixture
def store(tmp_path):
    return ResultStore(tmp_path / "nested" / "test.db")


def test_empty_store_lists_nothing(store):
    assert store.list() == []


def test_save_and_list_round_trip(store):
    new_id = store.save(["fever", "cough"], PREDS)
    [saved] = store.list()
    assert saved.id == new_id
    assert saved.symptoms == ["fever", "cough"]
    assert saved.predictions == PREDS
    assert saved.created_at


def test_list_is_newest_first(store):
    first = store.save(["fever"], PREDS)
    second = store.save(["cough"], PREDS)
    assert [r.id for r in store.list()] == [second, first]


def test_delete_removes_only_target(store):
    keep = store.save(["fever"], PREDS)
    drop = store.save(["cough"], PREDS)
    assert store.delete(drop) is True
    assert [r.id for r in store.list()] == [keep]


def test_delete_missing_returns_false(store):
    assert store.delete(999) is False


def test_sql_metacharacters_are_stored_literally(store):
    evil = "x'); DROP TABLE saved_results;--"
    store.save([evil], PREDS)
    assert store.list()[0].symptoms == [evil]
    with sqlite3.connect(store.db_path) as conn:  # table still exists
        assert conn.execute("SELECT COUNT(*) FROM saved_results").fetchone()[0] == 1


def test_get_returns_one_result_or_none(store):
    new_id = store.save(["fever"], PREDS)
    assert store.get(new_id).symptoms == ["fever"]
    assert store.get(new_id + 1) is None
