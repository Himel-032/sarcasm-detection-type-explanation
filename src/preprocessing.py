import re
import html
try:
    import ftfy
except ImportError:
    ftfy = None

def repair_mojibake(text: str) -> str:
    """
    Repairs broken UTF-8 encoding (mojibake) where UTF-8 text was misread as Latin-1/Windows-1252.
    Uses ftfy if available with rule-based heuristics fallback for common mojibake sequences.
    """
    if not isinstance(text, str) or not text.strip():
        return "" if text is None else str(text)
    
    # Unescape HTML entities first (e.g., &amp; &lt; &gt; &#39;)
    text = html.unescape(text)
    
    # Apply ftfy if available
    if ftfy is not None:
        text = ftfy.fix_text(text)
    
    # Common residual mojibake manual substitutions for robustness
    mojibake_map = {
        'â€™': "'",
        'â€˜': "'",
        'â€œ': '"',
        'â€': '"',
        'â€“': '-',
        'â€”': '—',
        'â€¦': '...',
        'Â': '',
        'Ã©': 'é',
        'Ã¨': 'è',
        'Ã ': 'à',
        'Ã±': 'ñ',
        'Ã¼': 'ü',
        'Ã¶': 'ö',
        'Ã¤': 'ä',
        'âœ¨': '✨',
        'ðŸ˜': '😂',
        'ðŸ': '',
        'âœ': '',
    }
    for bad, good in mojibake_map.items():
        if bad in text:
            text = text.replace(bad, good)
            
    # Try Latin-1 encode to UTF-8 decode heuristic if byte pattern is detected
    try:
        if any(c in text for c in ['Ã', 'â', 'ð']):
            re_encoded = text.encode('latin-1').decode('utf-8')
            text = re_encoded
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass

    return text.strip()


def clean_text(text: str) -> str:
    """
    Performs standard preprocessing for sarcasm detection:
    1. Repairs mojibake and unescapes entities.
    2. Lowercases text.
    3. Normalizes URLs to <URL>.
    4. Normalizes @mentions to <USER>.
    5. Normalizes hashtags: strips '#' but preserves the word token.
    6. Normalizes repeated punctuation (e.g., '!!!' -> '!', '???' -> '?').
    7. Preserves emojis/emoticons, compressing runs of 3+ identical emojis to 2.
    8. Preserves stopwords, negation, and grammar for transformer tokenization.
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Repair mojibake
    text = repair_mojibake(text)
    
    # 2. Lowercase
    text = text.lower()
    
    # 3. Normalize URLs
    url_pattern = re.compile(r'https?://\S+|www\.\S+')
    text = url_pattern.sub('<URL>', text)
    
    # 4. Normalize User Mentions
    mention_pattern = re.compile(r'@\w+')
    text = mention_pattern.sub('<USER>', text)
    
    # 5. Normalize hashtags: strip '#' but keep the word
    hashtag_pattern = re.compile(r'#(\w+)')
    text = hashtag_pattern.sub(r'\1', text)
    
    # 6. Normalize repeated punctuation (runs of 2+ of the same punctuation compressed to 1)
    text = re.sub(r'([!?.,~])\1+', r'\1', text)
    # Normalize alternating/mixed punctuation like !?!? -> !?
    text = re.sub(r'(!\?|\?!)+', r'?!', text)
    
    # 7. Normalize repeated characters (e.g., "soooo" -> "soo", "loool" -> "lol") - max 2
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    
    # 8. Clean up whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text
