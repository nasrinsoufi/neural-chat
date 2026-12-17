import pytest

from evaluation.evaluator import calculate_coverage


def test_full_coverage():
    response = "Python is a general-purpose programming language."

    facts = ["programming language", "general-purpose"]

    assert calculate_coverage(response, facts) == 100.0


def test_partial_coverage():
    response = "Python is a programming language."

    facts = ["programming language", "general-purpose"]

    assert calculate_coverage(response, facts) == 50.0


def test_zero_coverage():
    response = "Python is useful."

    facts = ["programming language", "general-purpose"]

    assert calculate_coverage(response, facts) == 0.0


def test_case_insensitive_coverage():
    response = "PYTHON IS A PROGRAMMING LANGUAGE."

    facts = ["programming language"]

    assert calculate_coverage(response, facts) == 100.0


def test_empty_required_facts():
    assert calculate_coverage("Any response", []) == 0.0