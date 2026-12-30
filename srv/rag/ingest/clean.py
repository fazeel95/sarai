import html
import re
import unicodedata

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
PHONE = re.compile(r"(?<![\w-])(?:\+\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}(?![\w-])")


def clean_text(raw: str, max_chars: int = 4000) -> str:
    text = html.unescape(raw)
    text = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", text)
    text = re.sub(r"</?[a-zA-Z][^>]*>", " ", text)
    text = unicodedata.normalize("NFKC", text)
    text = EMAIL.sub("[email]", text)
    text = PHONE.sub("[phone]", text)
    return " ".join(text.split())[:max_chars]