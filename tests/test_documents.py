from evidence_assistant.services.documents import split_pages


def test_split_pages_preserves_page_number_and_content():
    pieces = split_pages([(4, "Leave requests go through the leave portal.")])

    assert len(pieces) == 1
    assert pieces[0][0] == 4
    assert "leave portal" in pieces[0][1]


def test_split_pages_skips_blank_pages():
    assert split_pages([(1, "  ")]) == []
