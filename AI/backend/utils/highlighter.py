import html
import re


LEET_MAP = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
    }
)

TOKEN_PATTERN = re.compile(r"\b[\w@#$*!]+\b", re.UNICODE)


def normalize_token(token):
    token = token.lower().translate(LEET_MAP)
    token = re.sub(r"(.)\1{2,}", r"\1\1", token)
    token = re.sub(r"[^a-z0-9\s]", "", token)
    return token.strip()


def highlight_text(text, abusive_words):
    abusive_lookup = {
        normalize_token(word)
        for word in abusive_words
        if normalize_token(word)
    }

    def replace(match):
        token = match.group(0)
        normalized = normalize_token(token)
        escaped = html.escape(token)

        # 🔥 ROOT MATCHING (NEW LOGIC)
        if any(root in normalized for root in abusive_lookup):
            return f'<span style="color:red; font-weight:bold;">{escaped}</span>'

        return escaped

    highlighted = re.sub(TOKEN_PATTERN, replace, text)
    return highlighted.replace("\n", "<br>")