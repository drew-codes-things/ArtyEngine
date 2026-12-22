import pytest

from arty_engine.formats import (CARD, FITS, PARTLY, PROCESSOR, TOO_BIG, UNKNOWN_FIT, FORMATS, Hardware, Offer, alternatives,
                                 fit, format_token, quality_words, ranked_loss, recommend, refusal,
                                 speed_words)
from arty_engine.processor import DOTPROD
from arty_engine.store import FILE_TYPE_NAMES


SIZES = {"Q2_K": 3000, "Q4_0": 4400, "Q4_K_M": 4700, "Q5_K_M": 5400, "Q8_0": 8100, "F16": 15000, "MXFP4": 4400, "TQ2_0": 2200}


def offers(*formats, **sizes):
    return [Offer(f"m-{name}.gguf", sizes.get(name, SIZES.get(name, 1000)), name, pull=f"hf.co/a/b:{name}") for name in formats]


def card(usable=12000, native=False, spill=None, backend="cuda", beside=0):
    return Hardware(CARD, backend, native_fp4=native, no_fp4_reason="no FP4 here", usable_mb=usable, spill_mb=spill,
                    needed_beside_weights_mb=beside)


def cpu(*features, usable=64000):
    return Hardware(PROCESSOR, "cpu", features=frozenset(features), usable_mb=usable)


def chosen(found, hardware):
    picked, _ = recommend(found, hardware)
    return picked.name if picked else None


@pytest.mark.parametrize("file, token", [
    ("Qwen3-8B-Q4_K_M.gguf", "Q4_K_M"), ("qwen3-8b.q8_0.gguf", "q8_0"), ("dir/x-IQ4_XS.gguf", "IQ4_XS"),
    ("gpt-oss-20b-mxfp4.gguf", "mxfp4"), ("m-ptq1_0.gguf", "ptq1_0"), ("m-Q4_K_XL.gguf", "Q4_K_XL"), ("model.gguf", ""),
    ("m-F16-00001-of-00002.gguf", "F16"),
])
def test_the_format_is_read_from_the_file_name(file, token):
    assert format_token(file) == token


def test_every_format_the_engine_can_name_from_a_file_has_a_row():
    assert set(FILE_TYPE_NAMES.values()) <= set(FORMATS)


def test_the_best_quality_that_fits_is_chosen_and_a_near_equal_smaller_file_wins():
    found = offers("Q2_K", "Q4_K_M", "Q5_K_M", "Q8_0", "F16")
    assert chosen(found, card(usable=6000)) == "Q5_K_M"
    assert chosen(found, card(usable=24000)) == "Q8_0"


def test_the_context_and_the_rest_of_the_load_count_against_the_room():
    found = offers("Q4_K_M", "Q5_K_M")
    assert chosen(found, card(usable=6000)) == "Q5_K_M"
    assert chosen(found, card(usable=6000, beside=1000)) == "Q4_K_M"


@pytest.mark.parametrize("name", ["MXFP4", "NVFP4"])
def test_fp4_runs_on_a_card_without_it_and_only_lacks_the_speed_up(name):
    found = offers(name, "Q2_K")
    assert refusal(found[0], card()) == ""
    assert chosen(found, card()) == name
    words = speed_words(found[0], card())
    assert words.startswith("expected: the runtime has a card kernel") and "without the FP4 speed-up: no FP4 here" in words


def test_fp4_gets_the_speed_up_on_a_card_that_has_it():
    found = offers("MXFP4")
    assert chosen(found, card(native=True)) == "MXFP4"
    assert speed_words(found[0], card(native=True)) == "expected: uses the card's FP4 instructions"


def test_a_ternary_file_is_left_for_the_processor_on_a_cuda_card():
    found = offers("TQ2_0", "Q4_K_M")
    assert chosen(found, card(usable=3000, spill=8000)) == "Q4_K_M"
    assert refusal(found[0], card(backend="vulkan")) == ""
    assert refusal(found[0], cpu("avx2")) == ""


def test_an_unknown_format_is_listed_and_never_recommended():
    found = offers("Q4_K_XL", "Q2_K")
    assert chosen(found, card()) == "Q2_K"
    assert "does not know" in refusal(found[0], card())
    assert recommend(offers("PTQ1_0"), card())[0] is None


def test_one_file_is_recommended_however_poor_it_is():
    assert chosen(offers("Q2_K"), card()) == "Q2_K"
    assert alternatives(offers("Q2_K"), offers("Q2_K")[0], card())[1] is None


def test_a_file_that_fits_only_partly_takes_the_smallest_with_a_small_loss():
    found = offers("Q4_0", "Q4_K_M", "Q8_0")
    hardware = card(usable=1000, spill=16000)
    picked, why = recommend(found, hardware)
    assert picked.name == "Q4_K_M" and fit(picked, hardware) == PARTLY
    assert "part of it in processor memory" in why


def test_a_large_loss_that_fits_wholly_gives_way_to_a_better_file_that_fits_partly():
    found = offers("Q2_K", "Q4_K_M", "Q8_0")
    hardware = card(usable=4000, spill=16000)
    picked, why = recommend(found, hardware)
    assert picked.name == "Q4_K_M" and fit(picked, hardware) == PARTLY
    assert "large" in why and "part of it in processor memory" in why


def test_the_file_that_fits_wholly_is_kept_with_a_warning_when_every_better_one_that_loads_loses_a_large_amount():
    found = offers("Q2_K", "Q3_K_S", "Q8_0", Q3_K_S=4400)
    picked, why = recommend(found, card(usable=4000, spill=1000))
    assert picked.name == "Q2_K" and "warning: this file loses a large amount" in why


@pytest.mark.parametrize("hardware", [card(), card(usable=1000, spill=16000), card(usable=None)],
                         ids=["fits", "partly", "unknown fit"])
def test_the_only_choice_that_loses_a_large_amount_is_warned_about(hardware):
    picked, why = recommend(offers("Q2_K"), hardware)
    assert picked.name == "Q2_K" and "warning: this file loses a large amount" in why


@pytest.mark.parametrize("name", ["Q3_K_M", "Q8_0", "IQ2_M"])
def test_a_file_without_a_measured_large_loss_is_not_warned_about(name):
    assert "warning" not in recommend(offers(name), card())[1]


def test_a_format_without_a_figure_is_not_given_up_for_a_slower_file_on_a_guess():
    found = offers("IQ3_M", "Q4_K_M", IQ3_M=6600, Q4_K_M=8600)
    picked, why = recommend(found, card(usable=7500, spill=16000))
    assert picked.name == "IQ3_M" and "large" not in why and "no quality figure" in why


def test_a_file_that_fits_partly_replaces_a_large_loss_only_when_its_loss_was_measured():
    found = offers("Q2_K", "IQ4_XS", IQ4_XS=4400)
    assert chosen(found, card(usable=4000, spill=16000)) == "Q2_K"


@pytest.mark.parametrize("small", ["IQ1_S", "IQ1_M", "Q1_0"])
@pytest.mark.parametrize("names, best", [
    (("Q4_K_M",), "Q4_K_M"), (("IQ4_XS",), "IQ4_XS"), (("IQ3_M",), "IQ3_M"), (("Q3_K_S",), "Q3_K_S"),
    (("IQ4_XS", "Q4_K_M", "Q8_0"), "Q4_K_M"),
])
def test_a_format_under_two_bits_gives_way_to_a_file_of_enough_bits_that_fits_partly(small, names, best):
    sizes = {"IQ3_M": 12500, "Q3_K_S": 12400, "IQ4_XS": 14500, "Q4_K_M": 15750, "Q8_0": 27370, small: 6200}
    hardware = card(usable=7500, spill=28000)
    picked, why = recommend(offers(small, *names, **sizes), hardware)
    assert picked.name == best and fit(picked, hardware) == PARTLY
    assert small in why and "part of it in processor memory" in why


@pytest.mark.parametrize("hardware", [card(), card(usable=500, spill=16000), card(usable=None), cpu("avx2")],
                         ids=["fits", "partly", "unknown fit", "processor"])
@pytest.mark.parametrize("name", ["IQ1_S", "IQ1_M", "Q1_0"])
def test_a_format_under_two_bits_that_is_the_only_choice_is_said_to_answer_much_worse(name, hardware):
    picked, why = recommend(offers(name), hardware)
    assert picked.name == name and "warning" in why and "answers will be much worse" in why


def test_a_format_under_two_bits_is_kept_when_only_files_of_too_few_bits_fit_partly():
    found = offers("IQ1_S", "IQ3_S", "Q2_K", IQ1_S=6200, IQ3_S=11000, Q2_K=10000)
    picked, why = recommend(found, card(usable=7500, spill=28000))
    assert picked.name == "IQ1_S" and "answers will be much worse" in why


@pytest.mark.parametrize("squeezed", ["IQ2_XXS", "IQ2_XS", "IQ2_S"])
def test_an_ordinary_model_squeezed_to_about_two_bits_gives_way_or_is_warned_about(squeezed):
    hardware = card(usable=7500, spill=28000)
    picked, why = recommend(offers(squeezed, "Q4_K_M", **{squeezed: 6200, "Q4_K_M": 15750}), hardware)
    assert picked.name == "Q4_K_M" and f"{squeezed}, which fits wholly" in why
    assert "answers will be much worse" in recommend(offers(squeezed), hardware)[1]


def test_a_model_made_for_two_bits_does_not_give_way():
    found = offers("Q2_0", "Q4_K_M", Q2_0=6200, Q4_K_M=15750)
    picked, why = recommend(found, card(usable=7500, spill=28000))
    assert picked.name == "Q2_0" and "warning" not in why


@pytest.mark.parametrize("names", [("Q8_0", "F16"), ("Q8_0", "Q4_K_M")], ids=["nearly equal", "worse"])
def test_only_a_clearly_better_file_is_offered_as_better(names):
    found = offers(*names)
    assert alternatives(found, found[0], card(usable=24000))[1] is None


def test_a_noticeable_loss_that_fits_wholly_still_beats_a_better_file_that_fits_partly():
    found = offers("Q3_K_M", "Q8_0", Q3_K_M=3500)
    assert chosen(found, card(usable=4000, spill=16000)) == "Q3_K_M"


def test_nothing_that_fits_nowhere_is_recommended():
    hardware = card(usable=1000, spill=1000)
    picked, why = recommend(offers("Q4_K_M"), hardware)
    assert picked is None and "no file fits" in why
    assert fit(offers("Q4_K_M")[0], hardware) == TOO_BIG


def test_unreadable_memory_says_so_and_still_names_a_file():
    picked, why = recommend(offers("Q4_0", "Q4_K_M", "Q8_0"), card(usable=None))
    assert picked.name == "Q4_K_M" and "unknown" in why
    assert fit(picked, card(usable=None)) == UNKNOWN_FIT


@pytest.mark.parametrize("features, best", [
    (("avx2",), "Q4_K_M"), (("avx2", "amx"), "Q8_0"), ((DOTPROD,), "Q8_0"), ((), "Q8_0"),
])
def test_the_processor_prefers_formats_its_instructions_handle_fast(features, best):
    assert chosen(offers("Q4_0", "Q4_K_M", "Q8_0", "F16"), cpu(*features)) == best


def test_a_fast_format_of_poor_quality_does_not_beat_a_good_one():
    assert chosen(offers("Q2_K", "Q5_1"), cpu("avx512")) == "Q5_1"


def test_the_alternatives_are_one_smaller_and_one_better():
    found = offers("Q2_K", "Q4_0", "Q4_K_M", "Q5_K_M", "Q8_0", "F16")
    hardware = card(usable=5000, spill=50000)
    picked, _ = recommend(found, hardware)
    smaller, better = alternatives(found, picked, hardware)
    assert (picked.name, smaller.name, better.name) == ("Q4_K_M", "Q4_0", "Q5_K_M")
    assert fit(picked, hardware) == FITS and fit(better, hardware) == PARTLY
    assert alternatives(found, picked, card(usable=5000))[1] is None


@pytest.mark.parametrize("sizes, usable, best", [
    ({"IQ1_S": 1900, "IQ2_M": 3100, "Q2_K": 3400}, 12000, "Q2_K"),
    ({"IQ1_M": 2100, "IQ2_M": 3100}, 24000, "IQ2_M"),
])
def test_an_unmeasured_format_of_fewer_bits_does_not_win_by_being_smaller(sizes, usable, best):
    found = offers(*sizes, **sizes)
    hardware = card(usable=usable)
    picked, _ = recommend(found, hardware)
    assert picked.name == best


@pytest.mark.parametrize("ordered", [
    ("Q1_0", "IQ1_S", "IQ1_M", "TQ2_0", "Q2_0", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "Q2_K", "IQ3_XS", "IQ3_S", "Q3_K_S",
     "IQ3_M", "Q3_K_M"),
    ("Q3_K_M", "IQ4_XS", "Q3_K_L", "IQ4_NL", "Q4_0"),
])
def test_an_unmeasured_format_ranks_by_its_bits_between_the_measured_ones(ordered):
    losses = [ranked_loss(FORMATS[name]) for name in ordered]
    assert losses == sorted(losses, reverse=True) and len(set(losses)) == len(losses)


@pytest.mark.parametrize("hardware", [card(), card(usable=None)], ids=["fits", "unknown fit"])
def test_an_unmeasured_format_is_never_called_the_best_quality(hardware):
    picked, why = recommend(offers("IQ2_M"), hardware)
    assert picked.name == "IQ2_M"
    assert "best" not in why and "no quality figure" in why


def test_quality_is_told_in_words_with_the_measured_figure():
    assert quality_words(FORMATS["Q8_0"]).startswith("practically none") and "+0.0026" in quality_words(FORMATS["Q8_0"])
    assert quality_words(FORMATS["Q2_K"]).startswith("large")
    assert quality_words(FORMATS["IQ4_XS"]).startswith("not measured")
    assert quality_words(None).startswith("unknown")
    assert ranked_loss(FORMATS["IQ4_XS"]) >= FORMATS["Q4_K_M"].loss


def test_the_last_format_in_a_file_name_is_its_format():
    assert format_token("merge-q4_0-Q8_0.gguf") == "Q8_0"


def test_q5_0_is_told_with_its_own_figure():
    words = quality_words(FORMATS["Q5_0"])
    assert words.startswith("small (") and "+0.1316" in words


@pytest.mark.parametrize("name, fast_with", [("IQ4_XS", "amx"), ("Q2_K", "avx512")])
def test_a_format_is_expected_fast_only_with_the_instructions_that_have_its_kernel(name, fast_with):
    for feature in ("avx2", "avx512", "amx", DOTPROD):
        assert speed_words(offers(name)[0], cpu(feature)).startswith("expected fast") is (feature == fast_with)


def test_a_ternary_file_is_left_for_the_processor_on_a_rocm_card():
    assert "no card kernel" in refusal(offers("TQ2_0")[0], card(backend="rocm"))


def test_a_file_loads_partly_up_to_the_card_and_processor_memory_together():
    hardware = card(usable=1000, spill=1500)
    assert [fit(offers("Q4_0", Q4_0=size)[0], hardware) for size in (2500, 2501)] == [PARTLY, TOO_BIG]
    _, why = recommend(offers("Q4_K_M"), hardware)
    assert "needs 4700 MiB and 2500 MiB is usable" in why


def test_a_file_that_fits_only_partly_is_expected_much_slower():
    words = speed_words(offers("Q4_K_M")[0], card(usable=1000, spill=16000))
    assert words.startswith("expected much slower than a file that fits")
