"""
Shared text normalizer for Arabic/English code-switched medical ASR scoring.
Import and call normalize(text, level="standard") everywhere.
Three levels:
  light    — whitespace + punctuation + lowercase English only
  standard — light + Arabic orthography unification + digit unification  (default)
  heavy    — standard + diacritics stripped + tatweel removed
"""

import re
import unicodedata

# ── Arabic character maps ──────────────────────────────────────────────────────

# Alef variants → bare alef
_ALEF_MAP = str.maketrans("أإآٱ", "اااا")

# Taa marbuta → haa (common scoring convention)
_TAA_MAP = str.maketrans("ة", "ه")

# Yaa variants → dotless yaa
_YAA_MAP = str.maketrans("ى", "ي")

# Arabic-Indic digits → Western digits
_AR_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

# Tatweel (kashida, U+0640)
_TATWEEL = "ـ"

# Arabic diacritics / tashkeel (harakat)
_DIACRITICS_RE = re.compile(
    "[ؐ-ًؚ-ٰٟۖ-ۜ۟-۪ۤۧۨ-ۭ]"
)

# Punctuation to strip (Arabic + Latin)
_PUNCT_RE = re.compile(
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~"
    r"،؛؟…«»’‘“”]"
)

# Gap token — strip before scoring
_GAP_TOKEN_RE = re.compile(r"\[inaudible\]", re.IGNORECASE)


def _light(text: str) -> str:
    text = _GAP_TOKEN_RE.sub(" ", text)
    text = _PUNCT_RE.sub(" ", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _standard(text: str) -> str:
    text = _light(text)
    text = text.translate(_ALEF_MAP)
    text = text.translate(_TAA_MAP)
    text = text.translate(_YAA_MAP)
    text = text.translate(_AR_INDIC)
    return text


def _heavy(text: str) -> str:
    text = _standard(text)
    text = _DIACRITICS_RE.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


_LEVELS = {"light": _light, "standard": _standard, "heavy": _heavy}


def normalize(text: str, level: str = "standard") -> str:
    fn = _LEVELS.get(level)
    if fn is None:
        raise ValueError(f"Unknown normalization level '{level}'. Choose: light, standard, heavy")
    return fn(text)


def strip_inaudible(text: str) -> str:
    """Remove [inaudible] tokens before scoring (scores as deletions in WER)."""
    return re.sub(r"\s*\[inaudible\]\s*", " ", text, flags=re.IGNORECASE).strip()
