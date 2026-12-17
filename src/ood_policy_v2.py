"""Candidate for Russian sentiment input; not a review-domain classifier."""
import re

TOKEN = re.compile(r"[a-zA-Zа-яёА-ЯЁ]+")
CYR = re.compile(r"[а-яё]", re.I)
LAT = re.compile(r"[a-z]", re.I)
CODE = re.compile(r"\b(?:SELECT\b.*\bFROM|(?:def|class)\s+\w+\s*\(|(?:import|from)\s+\w+\s+(?:as|import)\b|(?:git|docker|pip)\s+(?:status|log|commit|run|pull|install)\b|(?:for|while)\b.*:\s*\w+\(|(?:print|console\.log)\s*\(|(?:const|let|var)\s+\w+\s*=)", re.I)
SPAM = re.compile(r"\b(?:скидк\w*|акци[яию]|бонус\w*|приз\w*|выигрыш\w*|миллион\w*|заработ\w*|бесплатн\w*|розыгрыш\w*)\b", re.I)
CALL = re.compile(r"\b(?:куп[и]|покупай\w*|подпис\w*|переход\w*|жми\w*|получ\w*|заработ\w*|регистр\w*|забирай\w*|выигра\w*)\b", re.I)


def clean_text(text):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>|https?://\S+|www\.\S+|\S+@\S+", " ", str(text)[:10000])).strip()


def candidate_reason(text, probability, vocabulary, threshold):
    """Return a rejection reason or None; scores alone never reject fluent Russian."""
    tokens = TOKEN.findall(text.lower())
    if not tokens:
        return "no_words"
    if CODE.search(text):
        return "code_pattern"
    cyr = [t for t in tokens if CYR.search(t)]
    lat = [t for t in tokens if LAT.search(t)]
    if not cyr or (len(lat)/len(tokens) > .5 and len(cyr)/len(tokens) < .3):
        return "foreign_or_translit"
    if sum(map(len, tokens))/len(tokens) < 2:
        return "fragmented_letters"
    letters = [c for c in text if c.isalpha()]
    caps = sum(c.isupper() for c in letters)/max(1,len(letters))
    punct = sum(not c.isalnum() and not c.isspace() for c in text)/max(1,len(text))
    coverage = sum(t in vocabulary for t in cyr)/len(cyr)
    if CALL.search(text) and SPAM.search(text) and (caps > .6 or punct > .15 or probability > threshold):
        return "promotional_spam"
    # Reject clear machine noise, not capitalization, punctuation or length alone.
    if coverage == 0 and (len(cyr) <= 2 or probability > threshold or punct > .25):
        return "unknown_fragment"
    if coverage < .25 and probability > threshold:
        return "model_and_low_coverage"
    if len(tokens)/max(1,len(text.split())) < .3 and probability > threshold:
        return "model_and_nonwords"
    return None
