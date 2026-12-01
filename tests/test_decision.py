from src.promotion.decision import decide_promotion


def test_first_model_promoted_when_it_beats_predispatch():
    d = decide_promotion(challenger_test_rmse=10.0, champion_test_rmse=None, predispatch_benchmark_rmse=15.0)
    assert d.promote is True
    assert d.beats_predispatch is True
    assert d.beats_champion is True


def test_first_model_not_promoted_when_it_loses_to_predispatch():
    d = decide_promotion(challenger_test_rmse=20.0, champion_test_rmse=None, predispatch_benchmark_rmse=15.0)
    assert d.promote is False
    assert d.beats_predispatch is False


def test_challenger_promoted_only_when_it_beats_both():
    d = decide_promotion(challenger_test_rmse=10.0, champion_test_rmse=12.0, predispatch_benchmark_rmse=15.0)
    assert d.promote is True


def test_challenger_not_promoted_if_it_loses_to_champion_even_if_it_beats_predispatch():
    d = decide_promotion(challenger_test_rmse=13.0, champion_test_rmse=12.0, predispatch_benchmark_rmse=15.0)
    assert d.beats_predispatch is True
    assert d.beats_champion is False
    assert d.promote is False


def test_challenger_not_promoted_if_it_loses_to_predispatch_even_if_it_beats_champion():
    d = decide_promotion(challenger_test_rmse=16.0, champion_test_rmse=20.0, predispatch_benchmark_rmse=15.0)
    assert d.beats_champion is True
    assert d.beats_predispatch is False
    assert d.promote is False


def test_no_benchmark_available_never_promotes():
    d = decide_promotion(challenger_test_rmse=1.0, champion_test_rmse=None, predispatch_benchmark_rmse=float("nan"))
    assert d.promote is False
    assert "no predispatch benchmark" in d.reason
