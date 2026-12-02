import pytest

from arty_engine.config import Config
from arty_engine.naming import derive_name

DENSE = {"general.architecture": "qwen35", "general.name": "Qwen3.8-27B", "general.basename": "Qwen3.8-27B",
         "general.size_label": "27B", "general.base_model.0.name": "Qwen3.8 27B", "general.file_type": 10}
MOE = {"general.architecture": "qwen35moe", "general.name": "Qwen3.6-35B-A3B", "general.basename": "Qwen3.6-35B-A3B",
       "general.size_label": "35B-A3B", "general.file_type": 30, "qwen35moe.expert_count": 256, "qwen35moe.expert_used_count": 8}
WORDS = ("outlaw", "freed", "unfiltered")
UNFILTERED = {"general.architecture": "qwen35moe", "general.name": "Qwen3.6-35B-A3B-Unfiltered-Maker-Aggressive",
              "general.finetune": "3Ref", "general.basename": "KL0.0764", "general.size_label": "35B-A3B",
              "general.file_type": 30, "qwen35moe.expert_count": 256}
TERNARY = {"general.architecture": "qwen35", "general.name": "Ternary-Bonsai-2.5-27B", "general.size_label": "27B",
           "general.file_type": 41}
RENAMED_FINETUNE = {"general.architecture": "qwen35", "general.name": "Qwen38 Ara v5", "general.basename": "qwen38-ara",
                    "general.size_label": "27B", "general.file_type": 28}


@pytest.mark.parametrize("metadata, count, file_name, source, short, label", [
    (DENSE, 27_320_697_856, "Qwen3.8-27B-UD-Q2_K_XL.gguf", "hf.co/Someone/Qwen3.8-27B-GGUF:UD-Q2_K_XL", "qwen3.8-27b-q2kxl",
     "Qwen3.8 27B Q2_K_XL"),
    (MOE, 34_660_610_688, "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf", "hf.co/Someone/Qwen3.6-35B-A3B-GGUF:UD-IQ4_XS",
     "qwen3.6-35b-moe-a3b-iq4xs", "Qwen3.6 35B MoE A3B IQ4_XS"),
    (UNFILTERED, 34_660_610_688, "Qwen3.6-35B-A3B-Unfiltered-Maker-Aggressive-IQ4_XS.gguf", "",
     "qwen3.6-35b-moe-a3b-unfiltered-maker-aggressive-iq4xs", "Qwen3.6 35B MoE A3B Unfiltered Maker Aggressive IQ4_XS"),
    (RENAMED_FINETUNE, 27_320_697_856, "RVN-IQ2_S-mtp.gguf", "hf.co/Someone/Qwen3.8-27B-Outlaw-Freed-Unfiltered-GGUF:RVN-IQ2_S-mtp",
     "qwen3.8-27b-outlaw-freed-unfiltered-iq2s", "Qwen3.8 27B Outlaw Freed Unfiltered IQ2_S"),
    ({"general.architecture": "qwen3", "general.name": "Qwen3 14B", "general.basename": "Qwen3", "general.size_label": "14B",
      "general.file_type": 15}, 14_768_307_200, "", "", "qwen3-14b-q4km", "Qwen3 14B Q4_K_M"),
    ({"general.architecture": "qwen3", "general.name": "Qwen3 0.6B Instruct", "general.basename": "Qwen3",
      "general.size_label": "0.6B", "general.file_type": 7}, 596_049_920, "Qwen3-0.6B-Q8_0.gguf", "", "qwen3-0.6b-q8", "Qwen3 0.6B Q8"),
    ({"general.architecture": "qwen2vl", "general.name": "Qwen2.5 VL 7B Instruct", "general.basename": "Qwen2.5-VL",
      "general.size_label": "7B", "general.file_type": 15}, 7_615_616_512, "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf", "",
     "qwen2.5-vl-7b-q4km", "Qwen2.5-VL 7B Q4_K_M"),
    ({"general.architecture": "gemma4", "general.name": "Hf", "general.size_label": "12B", "general.base_model.0.name": "Gemma 4 12B It",
      "general.file_type": 2}, 11_907_350_576, "gemma-4-12b-it-qat-q4_0.gguf", "", "gemma4-12b-q4", "Gemma 4 12B Q4"),
    ({"general.architecture": "llama", "general.name": "Q6 Test", "general.file_type": 18}, 8_030_000_000, "", "",
     "test-8b-q6k", "Test 8B Q6_K"),
    (TERNARY, 27_320_697_856, "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf", "", "bonsai2.5-27b-q2", "Bonsai 2.5 27B Q2"),
    (TERNARY, 27_320_697_856, "", "", "bonsai2.5-27b-q2", "Bonsai 2.5 27B Q2"),
])
def test_names_come_from_the_model_file(metadata, count, file_name, source, short, label):
    named = derive_name(metadata, count, file_name, source, WORDS)
    assert (named.short, named.label) == (short, label)


def test_an_unknown_family_falls_back_to_the_file_name_words():
    named = derive_name({"general.architecture": "mystery", "general.name": "Hf"}, 3_200_000_000, "Mystery-Weights-Q4_K_M.gguf")
    assert named.short == "mystery-weights-3.2b-q4km" and named.label == "Mystery Weights 3.2B Q4_K_M"


def test_a_size_never_counts_as_a_family_version():
    assert derive_name({"general.name": "Llama-8B"}, 0, "Llama-8B-Q8_0.gguf").short == "llama-8b-q8"


@pytest.mark.parametrize("metadata", [
    {}, {"general.name": 5, "general.size_label": ["27B"], "general.file_type": "x"},
    {"general.name": "", "general.basename": None, "general.file_type": True}, {"general.architecture": 7, "7.expert_count": 9},
])
def test_odd_or_missing_metadata_still_gives_a_name(metadata):
    named = derive_name(metadata, 0, "", "")
    assert named.short == "model" and named.label == "Model"


def test_odd_metadata_with_a_file_name_uses_the_file_name():
    named = derive_name({"general.name": 5, "general.size_label": ["x"]}, 3_200_000_000, "weird.gguf")
    assert named.short == "weird-3.2b"


def test_a_moe_without_an_active_size_says_moe_only():
    named = derive_name({"general.architecture": "mix", "general.name": "Mixer 2.0", "mix.expert_count": 8}, 47_000_000_000,
                        "Mixer-2.0-Q4_K_M.gguf")
    assert named.short == "mixer2.0-47b-moe-q4km" and named.label == "Mixer 2.0 47B MoE Q4_K_M"


def test_restricted_words_come_first_in_their_listed_order():
    named = derive_name({"general.name": "Qwen3 8B freed"}, 0, "Qwen3-8B-Unfiltered-Q6_K.gguf", "", ("unfiltered", "freed"))
    assert named.short == "qwen3-8b-unfiltered-freed-q6k" and named.restricted


def test_without_restricted_words_unknown_words_still_stay_and_restrict():
    named = derive_name({"general.name": "Qwen3 8B freed"}, 0, "Qwen3-8B-Unfiltered-Q6_K.gguf")
    assert named.short == "qwen3-8b-freed-unfiltered-q6k" and named.restricted


@pytest.mark.parametrize("words", ["outlaw", ["two words"], [""], [5], ["-lead"]])
def test_restricted_words_must_be_a_list_of_single_words(words):
    with pytest.raises(ValueError, match="restricted_words"):
        Config(restricted_words=words)


def test_restricted_words_default_to_none():
    assert Config().restricted_words == [] and Config(restricted_words=["outlaw", "free-2"]).restricted_words == ["outlaw", "free-2"]


def test_a_family_after_a_leading_word_is_still_found():
    assert derive_name({"general.name": "Meta-Llama-3.1-8B-Instruct"}, 0, "Meta-Llama-3.1-8B-Instruct-Q6_K.gguf").short == \
        "llama3.1-8b-q6k"


def test_a_ternary_q2_and_a_qwen_q2_of_the_same_size_get_different_names():
    ternary = derive_name(TERNARY, 27_320_697_856, "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf")
    qwen = derive_name(DENSE, 27_320_697_856, "Qwen3.8-27B-UD-Q2_K_XL.gguf")
    assert ternary.short != qwen.short and (ternary.short, qwen.short) == ("bonsai2.5-27b-q2", "qwen3.8-27b-q2kxl")


PLAIN_QWEN = {"general.architecture": "qwen3", "general.name": "Qwen3 8B", "general.basename": "Qwen3", "general.size_label": "8B"}


@pytest.mark.parametrize("file_name, source, short", [
    ("Qwen3-8B-Outlaw-Q4_K_M.gguf", "hf.co/Someone/Qwen3-8B-Outlaw-GGUF:Q4_K_M", "qwen3-8b-outlaw-q4km"),
    ("Qwen3-8B-ZX-Q4_K_M.gguf", "hf.co/Someone/Qwen3-8B-ZX-GGUF:Q4_K_M", "qwen3-8b-zx-q4km"),
    ("Wild-Qwen3-8B-Q4_K_M.gguf", "hf.co/Someone/Wild-Qwen3-8B-GGUF:Q4_K_M", "qwen3-8b-wild-q4km"),
    ("Qwen3-8B-Q4_K_M.gguf", "hf.co/Someone/Qwen3-8B-Odd-GGUF:Q4_K_M", "qwen3-8b-odd-q4km"),
])
def test_a_word_that_is_not_plainly_the_family_stays_in_the_name_and_restricts(file_name, source, short):
    named = derive_name(PLAIN_QWEN, 8_000_000_000, file_name, source)
    assert named.short == short and named.restricted


def test_an_unknown_finetune_field_restricts_and_stays_in_the_name():
    named = derive_name({**PLAIN_QWEN, "general.finetune": "Ara"}, 8_000_000_000, "Qwen3-8B-Q4_K_M.gguf")
    assert named.short == "qwen3-8b-ara-q4km" and named.label == "Qwen3 8B Ara Q4_K_M" and named.restricted


@pytest.mark.parametrize("metadata, file_name, source", [
    ({**PLAIN_QWEN, "general.finetune": "Instruct"}, "Qwen3-8B-Instruct-Q4_K_M.gguf", "hf.co/Someone/Qwen3-8B-GGUF:Q4_K_M"),
    (DENSE, "Qwen3.8-27B-UD-Q2_K_XL.gguf", "hf.co/Someone/Qwen3.8-27B-GGUF:UD-Q2_K_XL"),
    ({"general.name": "Meta-Llama-3.1-8B-Instruct"}, "Meta-Llama-3.1-8B-Instruct-Q6_K.gguf", ""),
    (TERNARY, "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf", ""),
    ({"general.name": "Qwen3 235B"}, "Qwen3-235B-Q4_K_M-00001-of-00003.gguf", ""),
])
def test_plain_builds_are_not_restricted(metadata, file_name, source):
    assert not derive_name(metadata, 8_000_000_000, file_name, source).restricted


def test_a_restricted_word_in_the_owner_name_counts_but_other_owner_words_do_not():
    marked = derive_name(PLAIN_QWEN, 0, "Qwen3-8B-Q4_K_M.gguf", "hf.co/someone-outlaw/Qwen3-8B-GGUF:Q4_K_M", ("outlaw",))
    plain = derive_name(PLAIN_QWEN, 0, "Qwen3-8B-Q4_K_M.gguf", "hf.co/someone-else/Qwen3-8B-GGUF:Q4_K_M", ("outlaw",))
    assert marked.restricted and "outlaw" in marked.short and not plain.restricted and plain.short == "qwen3-8b-q4km"


def test_two_quants_of_one_model_get_different_names_and_labels():
    medium = derive_name(PLAIN_QWEN, 0, "Qwen3-8B-Q4_K_M.gguf")
    small = derive_name(PLAIN_QWEN, 0, "Qwen3-8B-Q4_K_S.gguf")
    assert (medium.short, small.short) == ("qwen3-8b-q4km", "qwen3-8b-q4ks") and medium.label != small.label


@pytest.mark.parametrize("name, file_name, short", [
    ("Qwen3 Embedding 0.6B", "Qwen3-Embedding-0.6B-Q8_0.gguf", "qwen3-0.6b-embed-q8"),
    ("Qwen3 Reranker 0.6B", "Qwen3-Reranker-0.6B-Q8_0.gguf", "qwen3-0.6b-reranker-q8"),
    ("Qwen2.5 Coder 32B Instruct", "Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf", "qwen2.5-32b-coder-q4km"),
    ("Llama 3.2 11B Vision Instruct", "Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf", "llama3.2-11b-vision-q4km"),
])
def test_role_words_stay_in_the_name_without_restricting(name, file_name, short):
    named = derive_name({"general.name": name}, 0, file_name)
    assert named.short == short and not named.restricted


def test_an_embedding_model_never_takes_the_plain_model_name():
    plain = derive_name({"general.name": "Qwen3 0.6B"}, 0, "Qwen3-0.6B-Q8_0.gguf")
    embed = derive_name({"general.name": "Qwen3 Embedding 0.6B"}, 0, "Qwen3-Embedding-0.6B-Q8_0.gguf")
    assert plain.short != embed.short and plain.label != embed.label


def test_a_very_long_name_is_cut_to_a_name_the_engine_accepts():
    from arty_engine.store import parse_name
    named = derive_name({"general.name": "Z" * 300}, 0, "", "")
    assert len(named.short) <= 64 and parse_name(named.short).display
    many = derive_name(PLAIN_QWEN, 0, "Qwen3-8B-" + "-".join(f"word{index}x" for index in range(40)) + "-Q4_K_M.gguf")
    assert len(many.short) <= 64 and many.short.startswith("qwen3-8b-") and many.short.endswith("-q4km") and many.restricted


def test_the_uploaders_own_name_in_a_repository_never_goes_into_the_short_name():
    named = derive_name(PLAIN_QWEN, 0, "Qwen3-8B-SomeoneLab-Q4_K_M.gguf", "hf.co/someone-lab/Qwen3-8B-SomeoneLab-GGUF:Q4_K_M")
    assert named.short == "qwen3-8b-q4km" and named.label == "Qwen3 8B Q4_K_M" and not named.restricted


@pytest.mark.parametrize("file_name, source", [
    ("Qwen3-8B-Q4_K_M.gguf", "hf.co/someone/Qwen3-8B-ZXC-GGUF:Q4_K_M"),
    ("Qwen3-8B-Q4_K_M.gguf", "hf.co/someone-jinzx/Qwen3-8B-GGUF:Q4_K_M"),
])
def test_a_restricted_word_counts_only_as_a_whole_word(file_name, source):
    named = derive_name(PLAIN_QWEN, 0, file_name, source, ("zx",))
    assert "-zx-" not in named.short


def test_a_short_restricted_word_inside_a_longer_one_is_not_added_twice():
    named = derive_name(PLAIN_QWEN, 0, "Qwen3-8B-outlawed-Q4_K_M.gguf", "hf.co/someone/Qwen3-8B-outlawed-GGUF:Q4_K_M",
                        ("outlawed", "outlaw"))
    assert named.short == "qwen3-8b-outlawed-q4km" and named.restricted


@pytest.mark.parametrize("name, expected", [
    ("qwen3-8b-zxc-high:latest Qwen3 8B (PC)", False),
    ("jinzx-model:latest", False),
    ("qwen3-8b-outlaw:latest Qwen3 8B Outlaw", True),
    ("my-zx:latest", True),
])
def test_a_served_name_or_label_restricts_only_on_a_whole_word(name, expected):
    from arty_engine.naming import names_a_restricted_word
    assert names_a_restricted_word(name, ("zx", "outlaw")) is expected
