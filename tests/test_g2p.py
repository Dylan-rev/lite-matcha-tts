from lite_matcha.symbols import SYMBOL_TO_ID, SYMBOLS
from lite_matcha.text.frontend import EnglishFrontend
from lite_matcha.text.normalize import normalize_text


def test_symbols_unique_and_pad_zero():
    assert SYMBOLS[0] == "_"
    assert len(SYMBOLS) == len(set(SYMBOLS))
    assert "AH0" in SYMBOL_TO_ID
    assert "OW1" in SYMBOL_TO_ID


def test_common_words_have_stress():
    fe = EnglishFrontend()
    phones = fe.text_to_phonemes("Hello world")
    assert "HH" in phones
    assert any(p.endswith("1") or p.endswith("2") for p in phones)
    joined = " ".join(phones)
    assert "OW1" in joined or "OW0" in joined or "EH" in joined


def test_oov_words_stay_in_vocab():
    fe = EnglishFrontend()
    phones = fe.text_to_phonemes("zorblax flibbertigibbet")
    assert phones
    for p in phones:
        assert p in SYMBOL_TO_ID
    # OOV content should still emit phonemes, not only BOS/EOS.
    content = [p for p in phones if p not in {"<bos>", "<eos>", " "}]
    assert len(content) >= 4


def test_punctuation_and_pauses():
    fe = EnglishFrontend()
    phones = fe.text_to_phonemes("Wait, please.")
    assert "," in phones
    assert "." in phones


def test_number_and_abbreviation_normalization():
    assert "three" in normalize_text("I have 3 cats.")
    assert "mister" in normalize_text("Mr. Smith arrived.")
    assert "twenty" in normalize_text("Room 21")
    fe = EnglishFrontend()
    ids = fe.text_to_ids("Dr. Ada won 2nd place!")
    assert ids[0] == SYMBOL_TO_ID["<bos>"]
    assert all(isinstance(i, int) for i in ids)
    phones = fe.text_to_phonemes("Dr. Ada won 2nd place!")
    assert "!" in phones
