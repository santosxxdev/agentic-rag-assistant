from evals import metrics


def test_recall_at_k():
    assert metrics.recall_at_k(["a"], ["a", "b", "c"], 3) == 1.0
    assert metrics.recall_at_k(["a"], ["b", "c", "a"], 2) == 0.0
    assert metrics.recall_at_k(["a", "d"], ["a", "b"], 2) == 0.5
    assert metrics.recall_at_k([], ["a"], 1) == 0.0


def test_precision_at_k():
    assert metrics.precision_at_k(["a", "b"], ["a", "b", "x", "y"], 4) == 0.5
    assert metrics.precision_at_k(["a"], ["a"], 1) == 1.0
    assert metrics.precision_at_k(["a"], [], 3) == 0.0


def test_reciprocal_rank():
    assert metrics.reciprocal_rank(["a"], ["x", "a", "y"]) == 0.5
    assert metrics.reciprocal_rank(["a"], ["a"]) == 1.0
    assert metrics.reciprocal_rank(["a"], ["x", "y"]) == 0.0


def test_keyword_faithfulness_is_case_insensitive():
    assert metrics.keyword_faithfulness("The STDIO transport", ["stdio"]) == 1.0
    assert metrics.keyword_faithfulness("tools and resources", ["tools", "prompts"]) == 0.5
    assert metrics.keyword_faithfulness("anything", []) == 0.0


def test_mean():
    assert metrics.mean([1.0, 0.0]) == 0.5
    assert metrics.mean([]) == 0.0
