from evidence_assistant.demo import search


def test_demo_search_finds_relevant_handbook_passage():
    results = search("How should I request annual leave?")

    assert results
    assert "five working days" in results[0][0].content


def test_demo_search_returns_no_results_for_unmatched_question():
    assert search("What is the capital of Mars?") == []


def test_demo_portal_contains_guides_from_multiple_departments():
    from evidence_assistant.demo import PORTAL_CATEGORIES, documents

    assert len(documents) >= 12
    assert {"Engineering", "Finance", "People"}.issubset(PORTAL_CATEGORIES)


def test_demo_search_can_be_limited_to_a_department():
    results = search("How do I submit a travel expense?", category="Finance")

    assert results
    assert results[0][0].category == "Finance"
    assert "expense" in results[0][0].content.lower()
