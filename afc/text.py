"""Arabic text preprocessing: normalisation, tokenisation, sentence splitting and chunking."""
import re
import unicodedata

# --- character classes -------------------------------------------------------
DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
TATWEEL = "ـ"
URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")
HASHTAG = re.compile(r"#(\S+)")
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍]+")
ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
NON_WORD = re.compile(r"[^\w\s%.]")
MULTISPACE = re.compile(r"\s+")
ELONGATION = re.compile(r"(.)\1{2,}")  # "جمييييل" -> "جميل"

STOPWORDS = set("""
في من على الى إلى عن مع هذا هذه ذلك تلك التي الذي الذين ان أن إن او أو ثم كل قد لقد كان كانت يكون
هو هي هم هن انه أنه انها أنها بعد قبل عند حتى اذا إذا لا لم لن ما ماذا كما بين ايضا أيضا وقد وهو وهي
عليه عليها فيه فيها منه منها به بها له لها لهم و ف ب ل ك يا تم حيث غير خلال اي أي التى الى الي اللي
""".split())


def normalize_ar(text: str, keep_punct: bool = False) -> str:
    """Normalise Arabic text for matching / modelling.

    - strip URLs, @mentions, emojis; keep hashtag words (drop '#', '_' -> space)
    - remove diacritics (tashkeel) and tatweel, squeeze letter elongation
    - unify alef forms (أ إ آ ٱ -> ا), alef maqsura (ى -> ي), ta marbuta (ة -> ه), hamza carriers (ؤ ئ -> ء)
    - Arabic-Indic digits -> ASCII digits
    """
    if not isinstance(text, str):
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = URL.sub(" ", t)
    t = MENTION.sub(" ", t)
    t = HASHTAG.sub(lambda m: m.group(1).replace("_", " "), t)
    t = EMOJI.sub(" ", t)
    t = DIACRITICS.sub("", t).replace(TATWEEL, "")
    t = re.sub("[إأآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "ء").replace("ئ", "ء")
    t = t.translate(ARABIC_INDIC)
    t = ELONGATION.sub(r"\1", t)
    if not keep_punct:
        t = NON_WORD.sub(" ", t)
    return MULTISPACE.sub(" ", t).strip()


PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")
SUFFIXES = ("ها", "هم", "هن", "كم", "نا", "ات", "ون", "ين", "ان", "يه", "ه", "ي")


def light_stem(tok: str) -> str:
    """Very light Arabic stemmer (prefix/suffix stripping) used only for sparse retrieval."""
    for p in PREFIXES:
        if tok.startswith(p) and len(tok) - len(p) >= 3:
            tok = tok[len(p):]
            break
    if len(tok) > 4 and tok[0] in "وفبل" and not tok.startswith("ال"):
        tok = tok[1:]
    for s in SUFFIXES:
        if tok.endswith(s) and len(tok) - len(s) >= 3:
            tok = tok[: -len(s)]
            break
    return tok


def tokenize(text: str, stem: bool = False, drop_stop: bool = False):
    toks = normalize_ar(text).split()
    if drop_stop:
        toks = [t for t in toks if t not in STOPWORDS and len(t) > 1]
    if stem:
        toks = [light_stem(t) for t in toks]
    return toks


def sparse_tokens(text: str):
    """Tokens used by the sparse models (BM25, TF-IDF): normalised, stop-words removed, lightly stemmed."""
    return tokenize(text, stem=True, drop_stop=True)


SENT_SPLIT = re.compile(r"(?<=[.!؟?\n])\s+")


def split_sentences(text: str):
    return [s.strip() for s in SENT_SPLIT.split(text) if len(s.split()) >= 4]


def chunk_text(text: str, size: int = 120, overlap: int = 30):
    """Split a (raw) article into overlapping word windows. Raw text is kept for display."""
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    chunks, step = [], size - overlap
    for start in range(0, len(words), step):
        chunk = words[start:start + size]
        if len(chunk) < 25 and chunks:  # tiny tail -> merge into previous window
            break
        chunks.append(" ".join(chunk))
        if start + size >= len(words):
            break
    return chunks
