"""Shared, bounded transcript validation for explicitly enabled profiles."""
import re

from server.app import MAX_TEXT

_COUNT_WORDS = frozenset("""
    раз ноль нуль один одна одно два две три четыре пять шесть семь восемь девять
    десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать
    семнадцать восемнадцать девятнадцать двадцать тридцать сорок пятьдесят
    шестьдесят семьдесят восемьдесят девяносто сто двести триста четыреста
    пятьсот шестьсот семьсот восемьсот девятьсот тысяча тысячи тысяч
""".split())


def guarded_voice_transcript(text):
    """Fail closed on decoder loops; counting alone is OOD."""
    if len(text) > MAX_TEXT:
        return None  # The shared API owns its input-size validation.
    words = re.findall(r"[^\W_]+", text.casefold())
    for i, word in enumerate(words):
        if i >= 5 and words[i-5:i] == [word] * 5:
            return "asr_error"
        for n in range(2, 6):
            if i + 4*n > len(words):
                break
            block = words[i:i+n]
            if words[i:i+4*n] == block * 4:
                return "asr_error"
    if len(words) >= 3 and all(w.isdecimal() or w in _COUNT_WORDS for w in words):
        return "ood"
    return None

