# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Text handling: split a long text into takes, size each take's frame budget, normalise words for checking.

Rules from docs/FINDINGS.md and docs/QUALITY_GATES.md:
- every generate() call is a fresh style draw, so split only at paragraph or sentence ends; takes of about 120
  words held a cloned voice better than 330-word takes (tests/gpu_check.py, 27 Nov);
- a take may only START where the text starts a fresh thought: a sentence opening with "And", "But", "Then",
  "Down", ... continues the previous image and stays in the same take (production rule, 7 Sep: a take that opened
  "Down through your arms, all the way to your fingertips..." was "not even a real sentence" to the listener);
  a take may run up to `overshoot` words past the limit to reach a fresh thought, and a short last take joins the
  one before it;
- pause tags ([pause], [pause 2s], [pause 2.5]) never reach the model (it would read them aloud or stumble): they
  split the text, and the pause is inserted as silence;
- cap every request: the model's default budget of 4096 frames is a 325-s runaway.
"""
import re

FRAMES_PER_SECOND = 12.5
DEFAULT_PAUSE_S = 1.5
PAUSE_TAG = re.compile(r"\[\s*pause(?:\s+([\d.]+)\s*s?)?\s*\]", re.I)
# Sentence starts that continue the previous thought (production engine, English/German/Spanish lists).
_CONTINUATION = {
    "en": re.compile(r"^\W*(Down|Up|Into|Through|And|Or|But|Then|All the way|Across|Along|Over|Under|Toward|Onto|Out|"
                     r"Off|Nor|Yet|So|Until|While|Because)\b", re.I),
    "de": re.compile(r"^\W*(Und|Oder|Aber|Dann|Während|Weil|Bis|Sondern|Sodass|Er)\b", re.I),
    "es": re.compile(r"^\W*(Y|O|Pero|Entonces|Mientras|Porque|Hasta|Sino|Así que)\b", re.I),
}
_SENT_END = re.compile(r"(?<=[.!?…؟।])[\"'”’)\]]*\s+|(?<=[。！？])[”’」』）]*\s*")
_CJK_CHAR = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_SOFT_BREAK = re.compile(r"(?<=[,;:—–])\s+")


def words(text):
    """Units for sizing takes: whitespace-separated words, and each Chinese/Japanese character on its own."""
    t = PAUSE_TAG.sub(" ", text)
    return re.findall(r"\S+", _CJK_CHAR.sub(" ", t)) + _CJK_CHAR.findall(t)


def effective_chars(text):
    """Characters for the length budget and the length check. A Chinese/Japanese character takes about as long to
    say as two Latin letters plus their share of spaces, so it counts double."""
    t = PAUSE_TAG.sub(" ", text)
    return len(t) + len(_CJK_CHAR.findall(t))


def split_sentences(text):
    return [s.strip() for s in _SENT_END.split(text.strip()) if s.strip()]


def _split_long_sentence(sentence, max_words):
    """A sentence longer than a take: split at commas/semicolons/dashes, then hard at max_words."""
    if _CJK_CHAR.search(sentence) and len(sentence.split()) <= 2:       # Chinese/Japanese: cut at commas, then by size
        out, cur = [], ""
        for part in re.split(r"(?<=[，、；：,;])", sentence):
            while len(words(part)) > max_words:
                out.append(part[:max_words]); part = part[max_words:]
            if cur and len(words(cur + part)) > max_words:
                out.append(cur); cur = ""
            cur += part
        return out + ([cur] if cur else [])
    out, cur = [], []
    for part in _SOFT_BREAK.split(sentence):
        w = part.split()
        if cur and len(cur) + len(w) > max_words:
            out.append(" ".join(cur)); cur = []
        while len(w) > max_words:
            out.append(" ".join(w[:max_words])); w = w[max_words:]
        cur.extend(w)
    if cur:
        out.append(" ".join(cur))
    return out


def _join(parts):
    """Join pieces with a space, except after Chinese/Japanese text and its full-width punctuation."""
    out = ""
    for p in parts:
        if out and not (_CJK_CHAR.match(out[-1]) or out[-1] in "。！？，、；：」』）”’"):
            out += " "
        out += p
    return out


def starts_fresh(sentence, language="English"):
    """True when `sentence` may open a new take (it does not continue the previous thought)."""
    rule = _CONTINUATION.get(lang_code(language) or "en")
    return not (rule and rule.match(sentence or ""))


def split_takes(text, max_words=120, language="English", overshoot=None, min_words=None):
    """Pack whole sentences into takes of about `max_words` words. A take is closed before a sentence that would
    push it over the limit, but only where that sentence starts a fresh thought (or the take would run more than
    `overshoot` words past the limit). Paragraph ends are preferred cut points once a take holds half the limit.
    A last take shorter than `min_words` joins the one before it when the two fit in limit + overshoot."""
    overshoot = max_words // 2 if overshoot is None else overshoot
    min_words = min(60, max_words // 2) if min_words is None else min_words     # production: 60-word minimum
    takes, cur, n = [], [], 0
    paragraphs = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    for pi, para in enumerate(paragraphs):
        for sent in split_sentences(_join(para.split())):
            pieces = _split_long_sentence(sent, max_words) if len(words(sent)) > max_words else [sent]
            for piece in pieces:
                k = len(words(piece))
                if cur and n + k > max_words and (starts_fresh(piece, language) or n + k > max_words + overshoot):
                    takes.append(_join(cur)); cur, n = [], 0
                cur.append(piece); n += k
        last = pi == len(paragraphs) - 1
        if cur and not last and n >= max_words // 2:
            nxt = split_sentences(_join(paragraphs[pi + 1].split()))
            if not nxt or starts_fresh(nxt[0], language):
                takes.append(_join(cur)); cur, n = [], 0
    if cur:
        takes.append(_join(cur))
    if len(takes) > 1 and len(words(takes[-1])) < min_words and \
            len(words(takes[-2])) + len(words(takes[-1])) <= max_words + overshoot:
        takes[-2:] = [_join(takes[-2:])]
    return takes


def plan_takes(text, max_words=120, language="English", gap_s=0.45, default_pause_s=DEFAULT_PAUSE_S):
    """The render plan: [(take_text, silence_after_s), ...]. Pause tags split the text and become silence (they
    are never sent to the model); between takes inside a passage, `gap_s` of silence."""
    plan, pos, segments = [], 0, []
    for m in PAUSE_TAG.finditer(text):
        segments.append((text[pos:m.start()], float(m.group(1)) if m.group(1) else default_pause_s))
        pos = m.end()
    segments.append((text[pos:], None))
    for seg, pause in segments:
        takes = split_takes(seg, max_words, language) if seg.strip() else []
        for t in takes:
            plan.append([t, gap_s])
        if pause is not None and plan:     # the pause replaces the gap after this passage (none before any speech)
            plan[-1][1] = pause
    if plan:
        plan[-1][1] = 0.0
    return [tuple(p) for p in plan]


def frame_cap(text, frames_per_char=3.2, floor_frames=60):
    """Frame budget for one take. Healthy speech uses about 1.0-1.9 frames per character; slow voices use more (a
    65-wpm voice needed 3.2, a 51-wpm voice 3.4 in production; 2.6 truncated healthy slow takes). A take that hits
    the cap is treated as a runaway, so the cap sits above the length check's limit. Never remove the cap."""
    return int(effective_chars(text) * frames_per_char + floor_frames)


# ---------------------------------------------------------------- word normalisation for the word check
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
        "seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n):
    """English words for 0 <= n < 1,000,000 (enough for times, years, counts in narration)."""
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        return [_TENS[n // 10]] + ([_ONES[n % 10]] if n % 10 else [])
    if n < 1000:
        return [_ONES[n // 100], "hundred"] + (number_words(n % 100) if n % 100 else [])
    if 1100 <= n < 2000 or 2010 <= n < 2100:     # years are read in pairs: nineteen eighty four, twenty twenty six
        hi, lo = divmod(n, 100)
        return number_words(hi) + (["hundred"] if lo == 0 else (["oh"] + number_words(lo) if lo < 10 else number_words(lo)))
    if n < 1_000_000:
        return number_words(n // 1000) + ["thousand"] + (number_words(n % 1000) if n % 1000 else [])
    return list(str(n))


def _expand_numbers(text):
    def time_(m):
        h, mm = int(m.group(1)), int(m.group(2))
        return " ".join(number_words(h) + (["o'clock"] if mm == 0 else (["oh"] + number_words(mm) if mm < 10 else number_words(mm))))
    text = re.sub(r"\b(\d{1,2}):(\d{2})\b", time_, text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return re.sub(r"\d+", lambda m: " ".join(number_words(int(m.group()))) if len(m.group()) <= 6 else m.group(), text)


# Whisper language codes for the languages MOSS-TTS reads; an unknown name lets Whisper detect the language.
LANG_CODES = {"english": "en", "chinese": "zh", "mandarin": "zh", "cantonese": "yue", "german": "de", "spanish": "es",
              "french": "fr", "italian": "it", "portuguese": "pt", "japanese": "ja", "korean": "ko", "russian": "ru",
              "dutch": "nl", "polish": "pl", "turkish": "tr", "arabic": "ar", "hindi": "hi", "swedish": "sv",
              "czech": "cs", "greek": "el", "indonesian": "id", "vietnamese": "vi", "thai": "th", "ukrainian": "uk",
              "danish": "da", "finnish": "fi", "hebrew": "he", "hungarian": "hu", "macedonian": "mk", "malay": "ms",
              "persian": "fa", "farsi": "fa", "romanian": "ro", "swahili": "sw", "tagalog": "tl", "filipino": "tl"}
# The 31 languages MOSS-TTS Local v1.5 supports (model card).
MOSS_LANGUAGES = ["Chinese", "Cantonese", "English", "Arabic", "Czech", "Danish", "Dutch", "Finnish", "French",
                  "German", "Greek", "Hebrew", "Hindi", "Hungarian", "Italian", "Japanese", "Korean", "Macedonian",
                  "Malay", "Persian", "Polish", "Portuguese", "Romanian", "Russian", "Spanish", "Swahili", "Swedish",
                  "Tagalog", "Thai", "Turkish", "Vietnamese"]
_NO_SPACES = {"zh", "yue", "ja", "th"}          # scripts without spaces between words: compare characters instead
_CJK = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u0e00-\u0e7f"


def lang_code(language):
    return LANG_CODES.get(str(language or "").strip().lower())


def norm_words(text, language="English"):
    """Lower-case token list for matching a script against a transcript: pause tags dropped, curly apostrophes
    unified. English: digits spelled out, so '7:40' matches 'seven forty'. Other languages: letters of any alphabet
    (accents and umlauts folded: ü = u), digits as their own tokens; Chinese, Japanese and Thai: one token per character.
    Both sides go through the same function."""
    import unicodedata
    text = PAUSE_TAG.sub(" ", text).replace("’", "'").replace("‘", "'")
    code = lang_code(language) if language is not None else "en"
    if code == "en":
        return re.findall(r"[a-z]+(?:'[a-z]+)*", _expand_numbers(text).lower())
    text = unicodedata.normalize("NFKC", text).lower()
    if code in _NO_SPACES:
        return re.findall(rf"[{_CJK}]|[^\W\d_{_CJK}]+|\d+", text)
    # accents ignored for matching: a recogniser writing "donde" for "dónde" is not a missed word
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)*|\d+", text)
