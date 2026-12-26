#!/usr/bin/env python3
"""
Clean phonetic Devanagari -> readable Hinglish (Roman/English script) transliterator.
Designed for mixed English+Hindi UPSC lectures:
- Leaves all English / Latin / numbers / punctuation completely untouched.
- Converts Devanagari words with natural Hindi schwa deletion (e.g., मतलब -> matlab, देखना -> dekhna).
- Uses a high-frequency spoken Hindi override dictionary for natural spellings (accha, theek, hai, mein, etc.).
- Zero diacritics, pure ASCII English script output, zero words dropped.
"""

import re

DEV_WORD_RE = re.compile(r"[\u0900-\u097F]+")

# Independent vowels
VOWELS = {
    "\u0905": "a",   # अ
    "\u0906": "aa",  # आ
    "\u0907": "i",   # इ
    "\u0908": "ee",  # ई
    "\u0909": "u",   # उ
    "\u090a": "oo",  # ऊ
    "\u090b": "ri",  # ऋ
    "\u090f": "e",   # ए
    "\u0910": "ai",  # ऐ
    "\u0913": "o",   # ओ
    "\u0914": "au",  # औ
    "\u090d": "e",   # ऍ
    "\u0911": "o",   # ऑ
    "\u090e": "e",   # ऎ
    "\u0912": "o",   # ऒ
}

# Dependent vowel signs (matras)
MATRAS = {
    "\u093e": "a",   # ा
    "\u093f": "i",   # ि
    "\u0940": "ee",  # ी
    "\u0941": "u",   # ु
    "\u0942": "oo",  # ू
    "\u0943": "ri",  # ृ
    "\u0947": "e",   # े
    "\u0948": "ai",  # ै
    "\u094b": "o",   # ो
    "\u094c": "au",  # ौ
    "\u0945": "e",   # ॅ
    "\u0949": "o",   # ॉ
    "\u0946": "e",   # ॆ
    "\u094a": "o",   # ॊ
}

# Consonants (base without inherent 'a')
CONSONANTS = {
    "\u0915": "k",   "\u0916": "kh",  "\u0917": "g",   "\u0918": "gh",  "\u0919": "ng",
    "\u091a": "ch",  "\u091b": "chh", "\u091c": "j",   "\u091d": "jh",  "\u091e": "ny",
    "\u091f": "t",   "\u0920": "th",  "\u0921": "d",   "\u0922": "dh",  "\u0923": "n",
    "\u0924": "t",   "\u0925": "th",  "\u0926": "d",   "\u0927": "dh",  "\u0928": "n",
    "\u0929": "n",
    "\u092a": "p",   "\u092b": "ph",  "\u092c": "b",   "\u092d": "bh",  "\u092e": "m",
    "\u092f": "y",   "\u0930": "r",   "\u0931": "r",   "\u0932": "l",   "\u0933": "l",
    "\u0934": "l",   "\u0935": "v",
    "\u0936": "sh",  "\u0937": "sh",  "\u0938": "s",   "\u0939": "h",
    # Nukta precomposed consonants
    "\u0958": "q",   "\u0959": "kh",  "\u095a": "gh",  "\u095b": "z",
    "\u095c": "r",   "\u095d": "rh",  "\u095e": "f",   "\u095f": "y",
}

NUKTA_MAP = {
    "\u0915": "q",
    "\u0916": "kh",
    "\u0917": "gh",
    "\u091c": "z",
    "\u0921": "r",
    "\u0922": "rh",
    "\u092b": "f",
    "\u092f": "y",
}

VIRAMA = "\u094d"
NUKTA = "\u093c"
ANUSVARA = "\u0902"
CHANDRABINDU = "\u0901"
VISARGA = "\u0903"
DANDA = "\u0964"
DOUBLE_DANDA = "\u0965"

DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# High-frequency spoken Hindi words -> natural Hinglish spelling
HINGLISH_DICT = {
    "है": "hai", "हैं": "hain", "था": "tha", "थी": "thi", "थे": "the", "थीं": "theen",
    "हूं": "hoon", "हूँ": "hoon", "हो": "ho", "होगा": "hoga", "होगी": "hogi", "होंगे": "honge",
    "होता": "hota", "होती": "hoti", "होते": "hote", "हुआ": "hua", "हुई": "hui", "हुए": "hue",
    "नहीं": "nahin", "नहि": "nahin", "ना": "na", "मत": "mat",
    "मैं": "main", "में": "mein", "मे": "mein", "मै": "main", "हम": "hum", "हमें": "humein",
    "हमने": "humne", "हमारा": "humara", "हमारी": "humari", "हमारे": "humare",
    "आप": "aap", "आपने": "aapne", "आपका": "aapka", "आपकी": "aapki", "आपके": "aapke",
    "तुम": "tum", "यह": "yeh", "ये": "ye", "वह": "woh", "वो": "woh",
    "इस": "is", "इसने": "isne", "इसे": "ise", "इसको": "isko", "इसके": "iske", "इसकी": "iski", "इसका": "iska",
    "उस": "us", "उसने": "usne", "उसे": "use", "उसको": "usko", "उसके": "uske", "उसकी": "uski", "उसका": "uska",
    "इन": "in", "इनके": "inke", "इनकी": "inki", "इनका": "inka", "इन्हें": "inhein",
    "उन": "un", "उनके": "unke", "उनकी": "unki", "उनका": "unka", "उन्हें": "unhein",
    "क्या": "kya", "क्यों": "kyun", "क्योंकि": "kyunki", "क्युंकी": "kyunki",
    "कब": "kab", "कहां": "kahan", "कहाँ": "kahan", "कैसे": "kaise", "कैसा": "kaisa", "कैसी": "kaisi",
    "कौन": "kaun", "किस": "kis", "किसे": "kise", "किसको": "kisko", "किसने": "kisne",
    "कितने": "kitne", "कितना": "kitna", "कितनी": "kitni",
    "यहीं": "yahin", "यही": "yahi", "वहीं": "wahin", "वही": "wahi", "यहां": "yahan", "यहाँ": "yahan",
    "वहां": "wahan", "वहाँ": "wahan", "जहां": "jahan", "जहाँ": "jahan",
    "जब": "jab", "तब": "tab", "अब": "ab", "अभी": "abhi", "कभी": "kabhi", "सभी": "sabhi", "भी": "bhi",
    "और": "aur", "या": "ya", "पर": "par", "पे": "pe", "लेकिन": "lekin", "मगर": "magar",
    "अगर": "agar", "फिर": "phir", "तो": "to", "ही": "hi", "कि": "ki", "की": "ki", "के": "ke", "का": "ka",
    "को": "ko", "से": "se", "ने": "ne", "तक": "tak", "द्वारा": "dwara",
    "अच्छा": "accha", "अच्छी": "acchi", "अच्छे": "acche", "अच्छा़": "accha",
    "ठीक": "theek", "सही": "sahi", "गलत": "galat", "मतलब": "matlab", "यानी": "yaani", "यानि": "yaani",
    "देखना": "dekhna", "देखो": "dekho", "देखिए": "dekhiye", "देखते": "dekhte", "देखा": "dekha", "देखी": "dekhi",
    "समझना": "samajhna", "समझे": "samjhe", "समझो": "samjho", "समझिए": "samajhiye", "समझ": "samajh",
    "करना": "karna", "करते": "karte", "करता": "karta", "करती": "karti", "करो": "karo", "करिए": "kariye",
    "किया": "kiya", "किए": "kiye", "कर": "kar", "करके": "karke", "रहा": "raha", "रही": "rahi", "रहे": "rahe",
    "जाना": "jaana", "जाता": "jaata", "जाती": "jaati", "जाते": "jaate", "गया": "gaya", "गई": "gayi", "गए": "gaye",
    "आना": "aana", "आता": "aata", "आती": "aati", "आते": "aate", "आया": "aaya", "आई": "aayi", "आए": "aaye",
    "देना": "dena", "देता": "deta", "देती": "deti", "देते": "dete", "दिया": "diya", "दी": "di", "दिए": "diye",
    "लेना": "lena", "लेता": "leta", "लेती": "leti", "लेते": "lete", "लिया": "liya", "ली": "li", "लिए": "liye",
    "बोलना": "bolna", "बोलते": "bolte", "बोला": "bola", "कहना": "kehna", "कहते": "kehte", "कहा": "kaha",
    "लगता": "lagta", "लगती": "lagti", "लगते": "lagte", "लगा": "laga", "चाहिए": "chahiye", "चाहिये": "chahiye",
    "चीए": "chahiye", "मुझा": "mujhe", "मैंसे": "mein se", "बेकार": "bekar", "ज़्यादातर": "zyadatar",
    "होनी": "honi", "होने": "hone", "होना": "hona", "सकता": "sakta", "सकती": "sakti", "सकते": "sakte",
    "होनी": "honi", "होने": "hone", "होना": "hona", "सकता": "sakta", "सकती": "sakti", "सकते": "sakte",
    "पड़ता": "padta", "पड़ती": "padti", "पड़ते": "padte", "पड़ा": "pada",
    "अंदर": "andar", "बाहर": "bahar", "ऊपर": "upar", "नीचे": "neeche", "आगे": "aage", "पीछे": "peeche",
    "पहले": "pehle", "पहला": "pehla", "पहली": "pehli", "बाद": "baad", "साथ": "saath", "बीच": "beech",
    "दोनों": "dono", "तीनों": "teeno", "चारों": "charo", "सब": "sab", "सारे": "saare", "सारा": "saara", "सारी": "saari",
    "कुछ": "kuch", "बहुत": "bahut", "ज़्यादा": "zyada", "ज्यादा": "zyada", "कम": "kam",
    "एक": "ek", "दो": "do", "तीन": "teen", "चार": "chaar", "पांच": "paanch", "पाँच": "paanch",
    "लोग": "log", "लोगों": "logon", "लोगोंने": "logon ne", "बात": "baat", "बातें": "baatein",
    "चीज": "cheez", "चीज़": "cheez", "चीजें": "cheezein", "चीज़ें": "cheezein", "चीज़े": "cheezein", "चीजे": "cheezein",
    "तरीका": "tareeka", "तरीके": "tareeke", "तरह": "tarah", "वजह": "wajah", "सिर्फ": "sirf", "सिर्फ़": "sirf",
    "बस": "bas", "बार": "baar", "समय": "samay", "दिन": "din", "साल": "saal", "काम": "kaam",
    "नाम": "naam", "पता": "pata", "बड़ा": "bada", "बड़ी": "badi", "बड़े": "bade", "छोटा": "chhota", "छोटी": "chhoti",
    "नया": "naya", "नयी": "nayi", "नई": "nayi", "नए": "nae", "पुराना": "purana", "पुरानी": "purani",
    "दूसरा": "doosra", "दूसरी": "doosri", "दूसरे": "doosre", "तीसरा": "teesra", "तीसरी": "teesri",
    "अपना": "apna", "अपनी": "apni", "अपने": "apne", "मेरा": "mera", "मेरी": "meri", "मेरे": "mere",
    "तेरा": "tera", "तुम्हारा": "tumhara", "मुझे": "mujhe", "मुझको": "mujhko", "तुझे": "tujhe",
    "लिखो": "likho", "लिखना": "likhna", "लिखा": "likha", "पढ़ना": "padhna", "पढ़ो": "padho",
    "सुनो": "suno", "सुनना": "sunna", "बताओ": "batao", "बताना": "batana", "बताया": "bataya",
    "बना": "bana", "बनाया": "banaya", "बनाना": "banana", "बनाने": "banane", "रखा": "rakha", "रखना": "rakhna",
    "वैसे": "waise", "जैसे": "jaise", "ऐसे": "aise", "ऐसा": "aisa", "ऐसी": "aisi", "इतना": "itna", "इतने": "itne",
    "उतना": "utna", "उतने": "utne", "जितना": "jitna", "जितने": "jitne", "कोई": "koi", "कहीं": "kahin",
    "अरे": "are", "ओके": "okay", "हाँ": "haan", "हां": "haan", "जी": "ji", "भाई": "bhai", "सर": "sir",
    "इतिहास": "itihas", "राजनीति": "rajneeti", "अंग्रेज़": "angrez", "अंग्रेज": "angrez",
    "सरकार": "sarkar", "आंदोलन": "andolan", "क्रांति": "kranti", "आज़ादी": "aazadi", "आजादी": "aazadi",
    "अधिकार": "adhikar", "व्यवस्था": "vyavastha", "समाज": "samaj", "देश": "desh", "भारत": "bharat",
    "पार्ट": "part", "मिनट": "minute", "मिनिट": "minute", "क्लास": "class", "टॉपिक": "topic",
}

def _labial_nasal(next_ch: str) -> str:
    return "m" if next_ch in ("\u092a", "\u092b", "\u092c", "\u092d", "\u092e") else "n"


def transliterate_word(word: str) -> str:
    # Handle dandas / digits
    if word == DANDA or word == DOUBLE_DANDA:
        return "."
    word = word.translate(DEV_DIGITS).replace(DANDA, ".").replace(DOUBLE_DANDA, ".")
    if word in HINGLISH_DICT:
        return HINGLISH_DICT[word]

    # Tokenize into syllables: (kind, text, has_explicit_vowel_or_virama)
    # kind: 'C' (consonant), 'V' (independent vowel), 'O' (other)
    tokens = []
    i = 0
    n = len(word)
    while i < n:
        ch = word[i]
        if ch in VOWELS:
            tokens.append(["V", VOWELS[ch], True])
            i += 1
        elif ch in CONSONANTS:
            base = CONSONANTS[ch]
            i += 1
            if i < n and word[i] == NUKTA:
                base = NUKTA_MAP.get(ch, base)
                i += 1
            if i < n and word[i] == VIRAMA:
                tokens.append(["C", base, "virama"])
                i += 1
            elif i < n and word[i] in MATRAS:
                tokens.append(["C", base + MATRAS[word[i]], "matra"])
                i += 1
            else:
                tokens.append(["C", base, "inherent"])
        elif ch in (ANUSVARA, CHANDRABINDU):
            nxt = word[i + 1] if i + 1 < n else ""
            if ch == ANUSVARA:
                tokens.append(["O", _labial_nasal(nxt) if nxt else "n", True])
            else:
                tokens.append(["O", "n", True])
            i += 1
        elif ch == VISARGA:
            tokens.append(["O", "h", True])
            i += 1
        elif ch in MATRAS:
            tokens.append(["V", MATRAS[ch], True])
            i += 1
        elif ch in (VIRAMA, NUKTA):
            i += 1
        else:
            tokens.append(["O", ch, True])
            i += 1

    # Hindi schwa deletion rules on 'inherent' consonants:
    # 1. Word-final inherent 'a' is dropped (unless single consonant token).
    # 2. Word-medial inherent 'a' is dropped when preceded by VC (open vowel/matra/inherent)
    #    and followed by CV (consonant with explicit vowel/matra or word-final consonant).
    c_count = sum(1 for t in tokens if t[0] == "C")
    out = []
    for idx, (kind, val, flag) in enumerate(tokens):
        if kind == "C" and flag == "inherent":
            is_last = idx == len(tokens) - 1
            next_is_n = (idx + 1 < len(tokens) and tokens[idx + 1][0] == "O" and tokens[idx + 1][1] in ("n", "m"))
            if is_last and c_count >= 2:
                out.append(val)  # drop final schwa (e.g., मतलब् -> matlab)
            elif is_last and c_count == 1:
                out.append(val + "a")
            elif next_is_n and idx + 1 == len(tokens) - 1:
                # Word ends in anusvara (e.g., मैं/हैं/वहाँ handled in dict; fallback keep 'a')
                out.append(val + "a")
            else:
                # Check medial schwa deletion: VC _ CV
                prev_has_vowel = (idx > 0 and tokens[idx - 1][2] in ("matra", "inherent", True))
                next_is_c_with_vowel = (
                    idx + 1 < len(tokens)
                    and tokens[idx + 1][0] == "C"
                    and tokens[idx + 1][2] in ("matra", "inherent")
                )
                prev_is_matra_or_v = (idx > 0 and tokens[idx - 1][2] in ("matra", True))
                next_has_matra = (idx + 1 < len(tokens) and tokens[idx + 1][0] == "C" and tokens[idx + 1][2] == "matra")
                if prev_has_vowel and next_is_c_with_vowel and (prev_is_matra_or_v and next_has_matra) and len(tokens) >= 3:
                    out.append(val)  # drop medial schwa (e.g., देखना -> dekhna, करते -> karte)
                elif idx >= 1 and tokens[idx - 1][0] == "C" and tokens[idx - 1][2] == "inherent" and next_is_c_with_vowel and idx + 1 == len(tokens) - 1 and tokens[idx + 1][2] == "inherent" and len(tokens) == 4:
                    out.append(val)  # e.g., मतलब -> mat+l+b -> matlab
                else:
                    out.append(val + "a")
        else:
            out.append(val)

    res = "".join(out)
    # Small phonetic polish
    res = re.sub(r"aa$", "a", res)
    return res


def to_hinglish(text: str) -> str:
    """Convert any Devanagari runs in text into readable ASCII Hinglish script; preserve everything else."""
    if not text:
        return text
    text = text.replace("\ufffd", "")
    text = text.replace(DANDA, ".").replace(DOUBLE_DANDA, ".")
    return DEV_WORD_RE.sub(lambda m: transliterate_word(m.group(0)), text)


if __name__ == "__main__":
    samples = [
        "Regressive का मतलब क्या है? Negative. दोनों चीज़े होनी चाहिए इसके अंदर भी.",
        "तो देखते हैं आप में से कितने लोगों ने guess किया था कि feudal है. ठीक है बस दो मिनट के लिए.",
        "Simple English में है work of the state. अच्छी English में external affairs.",
        "अच्छा, देखना ठीक है. समझना ज़रूरी है कि इतिहास कैसे काम करता है.",
    ]
    for s in samples:
        print("IN :", s)
        print("OUT:", to_hinglish(s))
        print()
