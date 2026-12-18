from evidence_assistant.services.ranking import reciprocal_rank_fusion


def test_reciprocal_rank_fusion_rewards_results_found_by_both_retrievers():
    lexical = [("A", "a", 10.0), ("B", "b", 8.0)]
    semantic = [("B", "b", 0.91), ("C", "c", 0.84)]

    fused = reciprocal_rank_fusion([lexical, semantic])

    assert fused[0][1] == "b"
    assert {identity for _, identity, _ in fused} == {"a", "b", "c"}


def test_reciprocal_rank_fusion_handles_empty_results():
    assert reciprocal_rank_fusion([[], []]) == []
