from src.ood_policy_v2 import candidate_reason, clean_text

VOCAB = {"всё", "хорошо", "не", "понравилось", "я", "очень", "рада", "мне", "грустно", "спасибо", "купи", "скидка", "сейчас", "товар", "новый", "нравится"}

def test_short_and_emotional():
    for text in ["Всё хорошо", "Не понравилось", "Спасибо", "Я ОЧЕНЬ РАДА!!!", "Мне грустно"]:
        assert candidate_reason(text, .99, VOCAB, .85) is None

def test_invalid():
    for text in ["!!!", "I am happy", "SELECT id FROM users", "КУПИ СЕЙЧАС СКИДКА!!!", "фывапр"]:
        assert candidate_reason(text, .7, VOCAB, .85) is not None

def test_mixed_language_and_cleaning():
    assert candidate_reason("Мне нравится новый iPhone", .95, VOCAB, .85) is None
    assert clean_text("https://example.org") == ""
