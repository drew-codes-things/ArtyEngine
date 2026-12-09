import pytest

from bench import throughput

SECOND = throughput.NANOSECONDS_PER_SECOND


def test_240_tokens_in_12_seconds_is_20_tokens_per_second():
    assert throughput.tokens_per_second(240, 12 * SECOND) == 20.0


@pytest.mark.parametrize("duration", [None, 0, -5, "12"])
def test_a_missing_or_unusable_duration_is_unavailable_not_zero(duration):
    assert throughput.tokens_per_second(240, duration) == throughput.UNAVAILABLE


def test_a_missing_token_count_is_unavailable():
    assert throughput.tokens_per_second(None, 12 * SECOND) == throughput.UNAVAILABLE


def test_zero_tokens_over_a_real_duration_is_a_real_zero():
    assert throughput.tokens_per_second(0, 12 * SECOND) == 0.0


def test_an_empty_sample_has_no_median_and_no_rate():
    assert throughput.median_rate([]) == throughput.UNAVAILABLE
    assert throughput.generated_rate([]) == throughput.UNAVAILABLE
    assert throughput.prompt_rate([]) == throughput.UNAVAILABLE


def test_the_median_ignores_unavailable_rates():
    assert throughput.median_rate([10.0, throughput.UNAVAILABLE, 30.0]) == 20.0
    assert throughput.median_rate([throughput.UNAVAILABLE]) == throughput.UNAVAILABLE


def test_prompt_and_generated_rates_come_from_separate_fields():
    reply = {"prompt_eval_count": 600, "prompt_eval_duration": 2 * SECOND, "eval_count": 240, "eval_duration": 12 * SECOND}
    assert throughput.prompt_rate([reply]) == 300.0
    assert throughput.generated_rate([reply]) == 20.0


def test_a_reply_missing_one_duration_makes_the_whole_rate_unavailable():
    replies = [{"eval_count": 100, "eval_duration": 5 * SECOND}, {"eval_count": 140}]
    assert throughput.generated_rate(replies) == throughput.UNAVAILABLE


def test_counts_and_durations_add_up_across_replies():
    replies = [{"eval_count": 100, "eval_duration": 5 * SECOND}, {"eval_count": 140, "eval_duration": 7 * SECOND}]
    assert throughput.generated_rate(replies) == 20.0


def test_shown_inputs_carry_the_counts_and_units():
    reply = {"eval_count": 240, "eval_duration": 12 * SECOND}
    rate = throughput.generated_rate([reply])
    assert throughput.shown(rate, [reply], "eval_count", "eval_duration", True) == {
        "value": 20.0, "unit": "tok/s", "samples": [{"tokens": 240, "seconds": 12.0}]}
    assert throughput.shown(rate, [reply], "eval_count", "eval_duration", False) == 20.0


def test_shown_inputs_for_a_missing_duration_stay_unavailable():
    reply = {"eval_count": 240}
    shown = throughput.shown(throughput.generated_rate([reply]), [reply], "eval_count", "eval_duration", True)
    assert shown == {"value": "unavailable", "unit": "tok/s", "samples": [{"tokens": 240, "seconds": "unavailable"}]}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_value_that_is_not_finite_is_unavailable(value):
    assert throughput.tokens_per_second(value, 12 * SECOND) == throughput.UNAVAILABLE
    assert throughput.tokens_per_second(240, value) == throughput.UNAVAILABLE
    assert throughput.median_rate([value]) == throughput.UNAVAILABLE


def test_a_reply_with_a_negative_duration_makes_the_rate_unavailable():
    replies = [{"eval_count": 100, "eval_duration": 20 * SECOND}, {"eval_count": 140, "eval_duration": -8 * SECOND}]
    assert throughput.generated_rate(replies) == throughput.UNAVAILABLE


def test_unavailable_rates_are_counted():
    assert throughput.unavailable_count([10.0, throughput.UNAVAILABLE, float("nan"), 30.0]) == 2
    assert throughput.unavailable_count([]) == 0


def test_a_missing_token_count_is_unavailable_not_zero():
    assert throughput.token_total([{"eval_count": 3}, {"eval_count": 4}], "eval_count") == 7
    assert throughput.token_total([{"eval_count": 3}, {}], "eval_count") == throughput.UNAVAILABLE
    assert throughput.token_total([], "eval_count") == throughput.UNAVAILABLE


def test_first_token_times_without_any_token_are_unavailable():
    assert throughput.median_seconds([0.2, None, 0.4]) == 0.3
    assert throughput.median_seconds([None, None]) == throughput.UNAVAILABLE
