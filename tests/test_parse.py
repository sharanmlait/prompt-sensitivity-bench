import pytest

from psbench.parse import parse_answer
from psbench.templates import render

Q = {"id": "q1", "source": "mmlu", "question": "Capital of France?",
     "choices": ["Berlin", "Madrid", "Paris", "Rome"], "answer": 2}


@pytest.mark.parametrize("text,expected", [
    ("C", "C"),
    ("c", "C"),
    ("C.", "C"),
    ("(C)", "C"),
    ("**C**", "C"),
    ("C) Paris", "C"),
    ("C. Paris", "C"),
    ("**C) Paris**", "C"),
    ("The answer is C.", "C"),
    ("The correct answer is (C) Paris.", "C"),
    ("Answer: C", "C"),
    ("I think the answer is not A. The answer is C.", "C"),
    ('{"answer": "C"}', "C"),
    ('```json\n{"answer": "c"}\n```', "C"),
    ("<think>maybe B... no</think>C", "C"),
    ("Paris is the capital of France.", "C"),   # option-text match
    ("A cat sat on the mat.", None),           # 'A' as an article must not count
    ("I don't know.", None),
    ("", None),
    ("<think>still thinking and ran out of tok", None),
    ("Either A or B.", None),
])
def test_letter_templates(text, expected):
    p = render("T1", Q)
    r = parse_answer(text, p, Q["choices"])
    assert r.label == expected
    if expected:
        assert r.index == "ABCD".index(expected)


@pytest.mark.parametrize("text,expected_index", [
    ("3", 2), ("(3)", 2), ("3. Paris", 2), ("The answer is 3", 2),
    ('{"answer": 3}', 2), ("Option (3) is correct", 2), ("7", None),
])
def test_number_template(text, expected_index):
    p = render("T2", Q)
    assert parse_answer(text, p, Q["choices"]).index == expected_index


def test_json_template_falls_back_to_plain_letter():
    p = render("T4", Q)
    r = parse_answer("C", p, Q["choices"])
    assert r.index == 2 and r.method == "bare"


def test_shuffled_template_maps_back_to_original_index():
    p = render("T6", Q)
    shown_label = next(lab for lab, i in p.label_to_index.items() if i == Q["answer"])
    assert parse_answer(shown_label, p, Q["choices"]).index == Q["answer"]
    # the displayed position of the right answer must differ from baseline for at least
    # some questions; here we only check the mapping is a permutation
    assert sorted(p.label_to_index.values()) == [0, 1, 2, 3]


def test_five_choice_question():
    q = {**Q, "choices": Q["choices"] + ["Lisbon"], "answer": 4}
    p = render("T1", q)
    assert parse_answer("E", p, q["choices"]).index == 4
    assert parse_answer("F", p, q["choices"]).index is None
