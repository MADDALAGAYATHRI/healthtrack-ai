import pytest

from healthtrack.followup import apply_answer, parse_ruled_out, suggest_followups
from healthtrack.ml.model import Prediction

FLU_OR_COVID = ["fever", "cough"]  # Influenza ~44% vs COVID-19 ~42%


@pytest.fixture
def flu_or_covid(model):
    return model.predict(FLU_OR_COVID)


def test_suggestions_exclude_entered_symptoms(model, flu_or_covid):
    suggestions = suggest_followups(model, flu_or_covid, FLU_OR_COVID, [])
    assert 0 < len(suggestions) <= 3
    assert not set(suggestions) & set(FLU_OR_COVID)


def test_suggestions_exclude_ruled_out_symptoms(model, flu_or_covid):
    first = suggest_followups(model, flu_or_covid, FLU_OR_COVID, [])
    again = suggest_followups(model, flu_or_covid, FLU_OR_COVID, [first[0]])
    assert first[0] not in again
    assert len(again) == len(first)  # the next-best question takes its place


def test_suggestions_target_symptoms_that_separate_the_leaders(model, flu_or_covid):
    suggestions = suggest_followups(model, flu_or_covid, FLU_OR_COVID, [])
    assert "chills" in suggestions or "loss of smell" in suggestions


def test_answering_yes_to_a_distinguishing_symptom_raises_top_confidence(model, flu_or_covid):
    assert "chills" in suggest_followups(model, flu_or_covid, FLU_OR_COVID, [])
    before = flu_or_covid[0]
    after = model.predict(FLU_OR_COVID + ["chills"])[0]
    assert before.condition == after.condition == "Influenza"
    assert after.confidence > before.confidence + 0.3


def test_no_questions_when_only_one_candidate(model):
    assert suggest_followups(model, [Prediction("Influenza", 0.96)], ["fever"], []) == []


def test_parse_ruled_out_keeps_only_known_symptoms(model):
    raw = "Chills, toothache, chills, <script>, loss of smell"
    assert parse_ruled_out(raw, model.vocabulary) == ["chills", "loss of smell"]


def test_apply_answer_yes_appends_symptom_and_unrules_it(model):
    form = {"symptoms": "fever, cough", "ruled_out": "chills", "answer_yes": "chills"}
    raw, ruled_out = apply_answer(form, model.vocabulary)
    assert raw == "fever, cough, chills"
    assert ruled_out == []


def test_apply_answer_no_records_ruled_out(model):
    form = {"symptoms": "fever, cough", "ruled_out": "loss of taste", "answer_no": "chills"}
    raw, ruled_out = apply_answer(form, model.vocabulary)
    assert raw == "fever, cough"
    assert ruled_out == ["loss of taste", "chills"]


def test_apply_answer_ignores_values_outside_vocabulary(model):
    form = {"symptoms": "fever", "answer_yes": "=cmd()", "answer_no": "toothache"}
    assert apply_answer(form, model.vocabulary) == ("fever", [])
