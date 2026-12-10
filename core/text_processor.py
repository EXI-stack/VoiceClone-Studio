import gc
import html
import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import torch

import config
from core.model_integrity import download_pinned_snapshot, revision_matches
from config import (
    ACCENTIK_REPO_ID,
    CHUNK_MAX_CHARS,
    CHUNK_MIN_CHARS,
    DB_PATH,
    DEFAULT_EMOTION_CATEGORIES,
    MODELS_DIR,
)


_WB_LEFT = r"(?<![А-Яа-яЁёA-Za-z0-9_\+])"
_WB_RIGHT = r"(?![А-Яа-яЁёA-Za-z0-9_\+])"
_VOWELS_RE = re.compile(r"[АЕЁИОУЫЭЮЯаеёиоуыэюя]")
_WORD_TOKEN_RE = re.compile(r"\+?[А-Яа-яЁё]+(?:\+[А-Яа-яЁё]*)*")

_REDOS_SUSPECT_RE = re.compile(r"\([^)]*[\+\*\{][^)]*\)[\+\*\{]")

_DOT_PLACEHOLDER = "\uE000"
_INITIALS_RE = re.compile(r"\b([А-ЯЁ])\.\s*([А-ЯЁ])\.\s*(?=[А-ЯЁ][а-яё]+)")
_SINGLE_INITIAL_RE = re.compile(r"\b([А-ЯЁ])\.\s+(?=[А-ЯЁ][а-яё]{2,})")
_ABBR_DOT_RE = re.compile(
    rf"{_WB_LEFT}(г|ул|д|кв|пр|просп|бул|пер|пл|обл|р-н|им|акад|проф|доц|ст|рис|табл|гл|стр|разд|ч|п|св|см|ср|ок|прим)\.(?=\s+[А-Яа-яЁё0-9])",
    re.IGNORECASE,
)

_SENT_SPLIT_ACCENT_RE = re.compile(r'(?<=[.!?…])(\s+)')
_SENT_BOUNDARY_RE = re.compile(r'([.!?…]+["\'»”\)\]]*)\s+')

_PREP_BEFORE_CHYOM_RE = re.compile(
    r"(?:^|[\s(\[«\"'—\-])(о|об|обо|в|во|на|при|по|кое)\s*[\-—]?\s*$",
    re.IGNORECASE,
)
_PREP_BEFORE_VSYOM_RE = re.compile(
    r"(?:^|[\s(\[«\"'—\-])(о|об|обо|в|во|на|при|по)\s*[\-—]?\s*$",
    re.IGNORECASE,
)


@dataclass
class TextChunk:
    index: int
    text: str
    is_paragraph_end: bool
    speaker_name: str = ""
    emotion_category: str = DEFAULT_EMOTION_CATEGORIES[0]
    is_clause_break: bool = False


class _TokenTypeIdsTokenizerShim:
    def __init__(self, tokenizer: Any):
        self._tokenizer = tokenizer

    def __call__(self, *args, **kwargs):
        out = self._tokenizer(*args, **kwargs)
        try:
            if "input_ids" in out and "token_type_ids" not in out:
                ids = out["input_ids"]
                if isinstance(ids, np.ndarray):
                    out["token_type_ids"] = np.zeros_like(ids)
                elif isinstance(ids, torch.Tensor):
                    out["token_type_ids"] = torch.zeros_like(ids)
                elif isinstance(ids, list):
                    out["token_type_ids"] = [0] * len(ids)
        except Exception:
            pass
        return out

    def __getattr__(self, name: str):
        return getattr(self._tokenizer, name)


def _patch_ruaccent_tokenizers(ruaccent_obj: Any) -> None:
    visited = set()

    def _walk(obj: Any, depth: int = 0) -> None:
        if obj is None or depth > 3 or id(obj) in visited:
            return
        visited.add(id(obj))
        tok = getattr(obj, "tokenizer", None)
        if tok is not None and not isinstance(tok, _TokenTypeIdsTokenizerShim):
            try:
                setattr(obj, "tokenizer", _TokenTypeIdsTokenizerShim(tok))
            except Exception:
                pass
        if hasattr(obj, "__dict__"):
            for val in list(vars(obj).values()):
                if isinstance(val, (list, tuple)):
                    for item in val:
                        _walk(item, depth + 1)
                elif isinstance(val, dict):
                    for item in val.values():
                        _walk(item, depth + 1)
                else:
                    _walk(val, depth + 1)

    _walk(ruaccent_obj)


class RussianNumberNormalizer:
    _UNITS_M = ["", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
    _UNITS_F = ["", "одна", "две", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
    _UNITS_GEN = ["ноля", "одного", "двух", "трёх", "четырёх", "пяти", "шести", "семи", "восьми", "девяти"]
    _UNITS_DAT = ["нолю", "одному", "двум", "трём", "четырём", "пяти", "шести", "семи", "восьми", "девяти"]
    _UNITS_PREP = ["ноле", "одном", "двух", "трёх", "четырёх", "пяти", "шести", "семи", "восьми", "девяти"]

    _TEENS = [
        "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать",
        "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
    ]
    _TEENS_GEN_PREP = [
        "десяти", "одиннадцати", "двенадцати", "тринадцати", "четырнадцати",
        "пятнадцати", "шестнадцати", "семнадцати", "восемнадцати", "девятнадцати",
    ]

    _TENS = [
        "", "десять", "двадцать", "тридцать", "сорок",
        "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто",
    ]
    _TENS_GEN_PREP = [
        "", "десяти", "двадцати", "тридцати", "сорока",
        "пятидесяти", "шестидесяти", "семидесяти", "восьмидесяти", "девяноста",
    ]

    _HUNDREDS = [
        "", "сто", "двести", "триста", "четыреста",
        "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот",
    ]
    _HUNDREDS_GEN = [
        "", "ста", "двухсот", "трёхсот", "четырёхсот",
        "пятисот", "шестисот", "семисот", "восьмисот", "девятисот",
    ]
    _HUNDREDS_PREP = [
        "", "ста", "двухстах", "трёхстах", "четырёхстах",
        "пятистах", "шестистах", "семистах", "восьмистах", "девятистах",
    ]

    _ORD_UNITS_STEM = {
        1: "перв", 2: "втор", 3: "трет", 4: "четвёрт", 5: "пят",
        6: "шест", 7: "седьм", 8: "восьм", 9: "девят", 10: "десят",
        11: "одиннадцат", 12: "двенадцат", 13: "тринадцат", 14: "четырнадцат",
        15: "пятнадцат", 16: "шестнадцат", 17: "семнадцат", 18: "восемнадцат", 19: "девятнадцат",
        20: "двадцат", 30: "тридцат", 40: "сороков", 50: "пятидесят",
        60: "шестидесят", 70: "семидесят", 80: "восьмидесят", 90: "девяност",
        100: "сот", 200: "двухсот", 300: "трёхсот", 400: "четырёхсот",
        500: "пятисот", 600: "шестисот", 700: "семисот", 800: "восьмисот", 900: "девятисот",
        1000: "тысячн",
    }

    _MONTHS_GEN = {
        1: "января", 2: "февраля", 3: "марта", 4: "апреля",
        5: "мая", 6: "июня", 7: "июля", 8: "августа",
        9: "сентября", 10: "октября", 11: "ноября", 12: "декабря",
    }

    @classmethod
    def _triplet_to_words(cls, n: int, feminine: bool = False, case: str = "nom") -> List[str]:
        words: List[str] = []
        h = n // 100
        rem = n % 100
        if h > 0:
            if case == "gen":
                words.append(cls._HUNDREDS_GEN[h])
            elif case == "prep":
                words.append(cls._HUNDREDS_PREP[h])
            else:
                words.append(cls._HUNDREDS[h])

        if 10 <= rem <= 19:
            if case in ("gen", "dat", "prep"):
                words.append(cls._TEENS_GEN_PREP[rem - 10])
            else:
                words.append(cls._TEENS[rem - 10])
        else:
            t = rem // 10
            u = rem % 10
            if t > 0:
                if case in ("gen", "dat", "prep"):
                    words.append(cls._TENS_GEN_PREP[t])
                else:
                    words.append(cls._TENS[t])
            if u > 0:
                if case == "gen":
                    words.append(
                        "одной" if (feminine and u == 1) else ("двух" if (feminine and u == 2) else cls._UNITS_GEN[u])
                    )
                elif case == "dat":
                    words.append("одной" if (feminine and u == 1) else cls._UNITS_DAT[u])
                elif case == "prep":
                    words.append("одной" if (feminine and u == 1) else cls._UNITS_PREP[u])
                else:
                    words.append(cls._UNITS_F[u] if feminine else cls._UNITS_M[u])
        return words

    @staticmethod
    def _plural_form(n: int, forms: tuple) -> str:
        rem100 = abs(n) % 100
        rem10 = abs(n) % 10
        if 11 <= rem100 <= 19:
            return forms[2]
        if rem10 == 1:
            return forms[0]
        if 2 <= rem10 <= 4:
            return forms[1]
        return forms[2]

    @classmethod
    def int_to_russian(cls, num: int, feminine: bool = False, case: str = "nom") -> str:
        if num == 0:
            return {"gen": "ноля", "dat": "нолю", "prep": "ноле"}.get(case, "ноль")
        if num < 0:
            return "минус " + cls.int_to_russian(-num, feminine=feminine, case=case)
        if num >= 1_000_000_000:
            return " ".join(cls.int_to_russian(int(d)) for d in str(num))

        parts: List[str] = []
        millions = (num // 1_000_000) % 1000
        thousands = (num // 1000) % 1000
        remainder = num % 1000

        if millions > 0:
            parts.extend(cls._triplet_to_words(millions, feminine=False, case=case))
            if case == "gen":
                parts.append("миллиона" if millions == 1 else "миллионов")
            elif case == "prep":
                parts.append("миллионе" if millions == 1 else "миллионах")
            else:
                parts.append(cls._plural_form(millions, ("миллион", "миллиона", "миллионов")))

        if thousands > 0:
            parts.extend(cls._triplet_to_words(thousands, feminine=True, case=case))
            if case == "gen":
                parts.append("тысячи" if thousands == 1 else "тысяч")
            elif case == "prep":
                parts.append("тысяче" if thousands == 1 else "тысячах")
            else:
                parts.append(cls._plural_form(thousands, ("тысяча", "тысячи", "тысяч")))

        if remainder > 0:
            parts.extend(cls._triplet_to_words(remainder, feminine=feminine, case=case))

        return " ".join(parts)

    @classmethod
    def _ordinal_word_from_stem(cls, num: int, gender_case_ending: str) -> str:
        if num <= 0 or num >= 1_000_000:
            return cls.int_to_russian(num)

        endings_for_3 = {
            "ый": "ий", "ой": "ий", "ий": "ий",
            "ая": "ья", "ое": "ье", "ые": "ьи",
            "ого": "ьего", "ому": "ьему", "ым": "ьим", "ом": "ьем",
            "ей": "ьей", "ую": "ью",
        }
        endings_for_2_6_7_8_40 = {
            "ый": "ой", "ий": "ой",
        }

        prefix_parts: List[str] = []
        thousands = (num // 1000) % 1000
        rem = num % 1000

        if thousands > 0 and rem == 0:
            if thousands == 1:
                stem = "тысячн"
            else:
                prefix_parts.append(cls.int_to_russian(thousands, feminine=True, case="gen").replace(" ", ""))
                stem = "тысячн"
            last_unit = 1000
        else:
            if thousands > 0:
                prefix_parts.append(cls.int_to_russian(thousands * 1000))
            h = (rem // 100) * 100
            t_u = rem % 100
            if h > 0 and t_u == 0:
                stem = cls._ORD_UNITS_STEM.get(h, "сот")
                last_unit = h
            else:
                if h > 0:
                    prefix_parts.append(cls._HUNDREDS[h // 100])
                if t_u in cls._ORD_UNITS_STEM:
                    stem = cls._ORD_UNITS_STEM[t_u]
                    last_unit = t_u
                else:
                    t = (t_u // 10) * 10
                    u = t_u % 10
                    if t > 0:
                        prefix_parts.append(cls._TENS[t // 10])
                    stem = cls._ORD_UNITS_STEM.get(u, "перв")
                    last_unit = u

        ending = gender_case_ending
        if last_unit == 3:
            ending = endings_for_3.get(gender_case_ending, gender_case_ending)
        elif last_unit in (2, 6, 7, 8, 40) and gender_case_ending in endings_for_2_6_7_8_40:
            ending = endings_for_2_6_7_8_40[gender_case_ending]

        prefix_str = " ".join(p for p in prefix_parts if p).strip()
        ord_word = f"{stem}{ending}"
        return f"{prefix_str} {ord_word}".strip() if prefix_str else ord_word

    @classmethod
    def normalize(cls, text: str) -> str:
        def _replace_date(m: re.Match) -> str:
            day = int(m.group(1))
            month = int(m.group(2))
            year = int(m.group(3))
            if 1 <= day <= 31 and 1 <= month <= 12 and 1000 <= year <= 2999:
                day_str = cls._ordinal_word_from_stem(day, "ого")
                month_str = cls._MONTHS_GEN[month]
                year_str = cls._ordinal_word_from_stem(year, "ого")
                return f"{day_str} {month_str} {year_str} года"
            return m.group(0)

        text = re.sub(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b", _replace_date, text)

        def _replace_in_year(m: re.Match) -> str:
            prep = m.group(1)
            yr = int(m.group(2))
            return f"{prep} {cls._ordinal_word_from_stem(yr, 'ом')} году"

        text = re.sub(
            rf"{_WB_LEFT}(в|во)\s+(\d{{4}})\s*(?:году|г\.)(?!\s*[А-Яа-яЁё])",
            _replace_in_year,
            text,
            flags=re.IGNORECASE,
        )

        def _replace_of_year(m: re.Match) -> str:
            yr = int(m.group(1))
            word = m.group(2).lower()
            if word == "году":
                return f"{cls._ordinal_word_from_stem(yr, 'ом')} году"
            return f"{cls._ordinal_word_from_stem(yr, 'ого')} года"

        text = re.sub(
            r"\b(1\d{3}|20\d{2})\s+(года|году|г\.)(?!\s*[А-Яа-яЁё])",
            _replace_of_year,
            text,
            flags=re.IGNORECASE,
        )
        _suffix_map = {
            "й": "ый", "ый": "ый", "ой": "ой", "ий": "ий",
            "я": "ая", "ая": "ая",
            "е": "ое", "ое": "ое", "ье": "ье",
            "го": "ого", "ого": "ого", "его": "ого",
            "му": "ому", "ому": "ому", "ему": "ому",
            "м": "ом", "ом": "ом", "ем": "ом", "ым": "ым", "им": "ым",
            "ю": "ую", "ую": "ую",
            "х": "ых", "ых": "ых", "их": "ых",
        }

        def _replace_ordinal_suffix(m: re.Match) -> str:
            num = int(m.group(1))
            sfx = m.group(2).lower()
            target_ending = _suffix_map.get(sfx, "ый")
            return cls._ordinal_word_from_stem(num, target_ending)

        text = re.sub(
            r"\b(\d{1,6})\s*-\s*(ого|его|ому|ему|ая|яя|ое|ее|ье|ый|ий|ой|ым|им|ом|ем|ую|юю|ых|их|го|му|й|я|е|м|ю|х)\b",
            _replace_ordinal_suffix,
            text,
            flags=re.IGNORECASE,
        )

        def _replace_decimal(m: re.Match) -> str:
            int_part = int(m.group(1))
            frac_str = m.group(2)
            frac_val = int(frac_str)
            int_words = cls.int_to_russian(int_part, feminine=True)
            whole_noun = "целая" if (int_part % 10 == 1 and int_part % 100 != 11) else "целых"
            frac_words = cls.int_to_russian(frac_val, feminine=True)
            if len(frac_str) == 1:
                denom = "десятая" if (frac_val % 10 == 1 and frac_val % 100 != 11) else "десятых"
            elif len(frac_str) == 2:
                denom = "сотая" if (frac_val % 10 == 1 and frac_val % 100 != 11) else "сотых"
            else:
                denom = "тысячная" if (frac_val % 10 == 1 and frac_val % 100 != 11) else "тысячных"
            return f"{int_words} {whole_noun} {frac_words} {denom}"

        text = re.sub(r"\b(\d{1,6})[,.](\d{1,3})\b", _replace_decimal, text)

        def _replace_percent(m: re.Match) -> str:
            val = int(m.group(1))
            noun = cls._plural_form(val, ("процент", "процента", "процентов"))
            return f"{cls.int_to_russian(val)} {noun}"

        text = re.sub(r"\b(\d{1,9})\s*%", _replace_percent, text)
        abbreviations = [
            (rf"{_WB_LEFT}и\s+т\.\s*д\.", "и так далее"),
            (rf"{_WB_LEFT}и\s+т\.\s*п\.", "и тому подобное"),
            (rf"{_WB_LEFT}т\.\s*е\.", "то есть"),
            (rf"{_WB_LEFT}т\.\s*к\.", "так как"),
            (rf"{_WB_LEFT}т\.\s*н\.", "так называемый"),
            (rf"{_WB_LEFT}в\s+т\.\s*ч\.", "в том числе"),
            (rf"{_WB_LEFT}др\.", "другие"),
            (rf"{_WB_LEFT}гг\.", "годы"),
            (rf"{_WB_LEFT}г\.(?=\s+[А-ЯЁ][а-яё]+)", "город"),
            (rf"{_WB_LEFT}г\.", "год"),
            (rf"{_WB_LEFT}вв\.", "века"),
            (rf"{_WB_LEFT}тыс\.", "тысяч"),
            (rf"{_WB_LEFT}млн\.?{_WB_RIGHT}", "миллионов"),
            (rf"{_WB_LEFT}млрд\.?{_WB_RIGHT}", "миллиардов"),
            (rf"{_WB_LEFT}руб\.", "рублей"),
            (rf"{_WB_LEFT}сек\.", "секунд"),
            (rf"{_WB_LEFT}мин\.", "минут"),
            (r"№\s*(\d+)", r"номер \1"),
        ]
        for pattern, repl in abbreviations:
            text = re.sub(pattern, repl, text, flags=re.IGNORECASE)

        def _replace_prep_gen(m: re.Match) -> str:
            prep = m.group(1)
            val = int(m.group(2))
            return f"{prep} {cls.int_to_russian(val, case='gen')}"

        text = re.sub(
            rf"{_WB_LEFT}(от|до|из|без|у|около|после|для|с|со)\s+(\d{{1,6}})\b",
            _replace_prep_gen,
            text,
            flags=re.IGNORECASE,
        )

        def _replace_prep_dat(m: re.Match) -> str:
            prep = m.group(1)
            val = int(m.group(2))
            return f"{prep} {cls.int_to_russian(val, case='dat')}"

        text = re.sub(
            rf"{_WB_LEFT}(к|ко)\s+(\d{{1,6}})\b",
            _replace_prep_dat,
            text,
            flags=re.IGNORECASE,
        )

        def _replace_num(match: re.Match) -> str:
            s = match.group(0)
            try:
                val = int(s)
                return cls.int_to_russian(val)
            except Exception:
                return s

        text = re.sub(r"\b\d{1,9}\b", _replace_num, text)
        return text


class RussianAccentizer:
    _active_engine_key: Optional[str] = None
    _accentik_model: Any = None
    _accentik_tokenizer: Any = None
    _ruaccent_instance: Any = None
    _lock = threading.RLock()

    @classmethod
    def _read_db_accent_setting(cls) -> str:
        try:
            if DB_PATH.exists():
                with sqlite3.connect(str(DB_PATH), timeout=2.0) as conn:
                    row = conn.execute(
                        "SELECT value FROM app_settings WHERE key = 'accent_model'"
                    ).fetchone()
                    if row and row[0] in ("accentik", "ruaccent"):
                        return str(row[0])
        except Exception:
            pass
        return "accentik"

    @classmethod
    def get_active_engine_key(cls) -> str:
        if cls._active_engine_key in ("accentik", "ruaccent"):
            return cls._active_engine_key
        cls._active_engine_key = cls._read_db_accent_setting()
        return cls._active_engine_key

    @classmethod
    def set_active_engine_key(cls, engine_key: str) -> None:
        if engine_key in ("accentik", "ruaccent"):
            cls._active_engine_key = engine_key

    @classmethod
    def is_engine_loaded(cls, engine_key: str) -> bool:
        if engine_key == "accentik":
            return cls._accentik_model is not None
        if engine_key == "ruaccent":
            return cls._ruaccent_instance is not None
        return False

    @classmethod
    def get_accentik_dir(cls) -> Path:
        return MODELS_DIR / "accentik"

    @classmethod
    def is_accentik_downloaded(cls) -> bool:
        d = cls.get_accentik_dir()
        revision = getattr(config, "ACCENTIK_REVISION", None)
        return (
            (d / "model.safetensors").exists()
            and (d / "config.json").exists()
            and revision_matches(d, revision)
        )

    @classmethod
    def get_ruaccent_dir(cls) -> Path:
        return MODELS_DIR / "ruaccent"

    @classmethod
    def is_ruaccent_downloaded(cls) -> bool:
        d = cls.get_ruaccent_dir()
        if not d.exists():
            return False
        total_bytes = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        return total_bytes > 10 * 1024 * 1024

    @classmethod
    def load_engine(cls, engine_key: Optional[str] = None) -> str:
        with cls._lock:
            target = engine_key or cls.get_active_engine_key()
            if target == "accentik":
                cls._load_accentik()
                return "Accentik (TeraSpace/accentik)"
            else:
                cls._load_ruaccent()
                return "RUAccent Turbo 3.1"

    @classmethod
    def _load_accentik(cls) -> None:
        with cls._lock:
            if cls._accentik_model is not None:
                return
            accentik_dir = cls.get_accentik_dir()
            revision = getattr(config, "ACCENTIK_REVISION", None)
            if not revision:
                raise RuntimeError("Для Accentik не задана закреплённая ACCENTIK_REVISION в config.py.")
            if not cls.is_accentik_downloaded():
                download_pinned_snapshot(ACCENTIK_REPO_ID, revision, accentik_dir)

            from transformers import AutoModel, AutoTokenizer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            cls._accentik_tokenizer = AutoTokenizer.from_pretrained(
                str(accentik_dir),
                local_files_only=True,
                trust_remote_code=True,
            )
            model = AutoModel.from_pretrained(
                str(accentik_dir),
                local_files_only=True,
                trust_remote_code=True,
            ).eval()
            model = model.to(device)
            cls._accentik_model = model

    @classmethod
    def _load_ruaccent(cls) -> None:
        with cls._lock:
            if cls._ruaccent_instance is not None:
                return
            from ruaccent import RUAccent

            workdir = str(cls.get_ruaccent_dir())
            acc = RUAccent()
            try:
                acc.load(
                    omograph_model_size="turbo3.1",
                    use_dictionary=True,
                    tiny_mode=False,
                    workdir=workdir,
                )
            except Exception:
                try:
                    acc.load(
                        omograph_model_size="turbo",
                        use_dictionary=True,
                        tiny_mode=False,
                        workdir=workdir,
                    )
                except Exception:
                    acc.load(
                        omograph_model_size="turbo3.1",
                        use_dictionary=False,
                        tiny_mode=True,
                        workdir=workdir,
                    )
            _patch_ruaccent_tokenizers(acc)
            cls._ruaccent_instance = acc

    @classmethod
    def unload_engine(cls, engine_key: str) -> None:
        with cls._lock:
            if engine_key == "accentik" and cls._accentik_model is not None:
                del cls._accentik_model
                del cls._accentik_tokenizer
                cls._accentik_model = None
                cls._accentik_tokenizer = None
            elif engine_key == "ruaccent" and cls._ruaccent_instance is not None:
                del cls._ruaccent_instance
                cls._ruaccent_instance = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @classmethod
    def unload_all(cls) -> None:
        cls.unload_engine("accentik")
        cls.unload_engine("ruaccent")

    @staticmethod
    def fix_russian_yo_grammar(text: str) -> str:
        if not text:
            return text

        def _repl_chyom(m: re.Match) -> str:
            if _PREP_BEFORE_CHYOM_RE.search(text[: m.start()]):
                return m.group(0)
            raw = m.group(0).replace("+", "")
            return raw.replace("ё", "е").replace("Ё", "Е")

        text = re.sub(rf"{_WB_LEFT}\+?ч\+?ём{_WB_RIGHT}", _repl_chyom, text, flags=re.IGNORECASE)

        def _repl_vsyom(m: re.Match) -> str:
            if _PREP_BEFORE_VSYOM_RE.search(text[: m.start()]):
                return m.group(0)
            raw = m.group(0).replace("+", "")
            return raw.replace("ё", "е").replace("Ё", "Е")

        text = re.sub(rf"{_WB_LEFT}\+?вс\+?ём{_WB_RIGHT}", _repl_vsyom, text, flags=re.IGNORECASE)

        def _repl_impossible(m: re.Match) -> str:
            raw = m.group(0).replace("+", "")
            return raw.replace("ё", "е").replace("Ё", "Е")

        text = re.sub(rf"{_WB_LEFT}\+?[тк]\+?ём{_WB_RIGHT}", _repl_impossible, text, flags=re.IGNORECASE)
        return text

    @staticmethod
    def is_sentence_already_accented(text: str) -> bool:
        words = _WORD_TOKEN_RE.findall(text)
        multi_vowel_count = 0
        stressed_count = 0
        for w in words:
            bare = w.replace("+", "")
            if len(_VOWELS_RE.findall(bare)) >= 2:
                multi_vowel_count += 1
                if "+" in w:
                    stressed_count += 1
        if multi_vowel_count == 0:
            return False
        return (stressed_count / multi_vowel_count) >= 0.45

    @classmethod
    def _process_with_accentik(cls, text: str, restore_yo: bool = True) -> str:
        with cls._lock:
            cls._load_accentik()
            if cls._accentik_model is None:
                return text

            manual_words: Dict[str, str] = {}
            for m in _WORD_TOKEN_RE.finditer(text):
                w = m.group(0)
                if "+" in w:
                    bare = w.replace("+", "").lower().replace("ё", "е")
                    manual_words[bare] = w

            with torch.inference_mode():
                try:
                    accented = cls._accentik_model.accentuate(
                        text,
                        restore_yo=restore_yo,
                        yo_threshold=0.90,
                        tokenizer=cls._accentik_tokenizer,
                    )
                except TypeError:
                    try:
                        accented = cls._accentik_model.accentuate(
                            text,
                            restore_yo=restore_yo,
                            tokenizer=cls._accentik_tokenizer,
                        )
                    except TypeError:
                        try:
                            accented = cls._accentik_model.accentuate(text, restore_yo=restore_yo)
                        except TypeError:
                            accented = cls._accentik_model.accentuate(text)

            if manual_words:
                def _restore_manual(match: re.Match) -> str:
                    word = match.group(0)
                    bare = word.replace("+", "").lower().replace("ё", "е")
                    if bare in manual_words:
                        return manual_words[bare]
                    return word

                accented = _WORD_TOKEN_RE.sub(_restore_manual, accented)

            return cls.fix_russian_yo_grammar(accented)

    @classmethod
    def _process_with_ruaccent(cls, text: str) -> str:
        with cls._lock:
            cls._load_ruaccent()
            if cls._ruaccent_instance is None:
                return text

            manual_tokens: Dict[str, str] = {}
            counter = 0

            def _protect_manual(m: re.Match) -> str:
                nonlocal counter
                word = m.group(0)
                if "+" in word:
                    key = f"XACC{counter}X"
                    manual_tokens[key] = word
                    counter += 1
                    return key
                return word

            protected = re.sub(r"[А-Яа-яЁёA-Za-z+\-]+", _protect_manual, text)
            accented = cls._ruaccent_instance.process_all(protected)
            for key, orig_word in manual_tokens.items():
                accented = re.sub(re.escape(key), lambda _, w=orig_word: w, accented, flags=re.IGNORECASE)
            return cls.fix_russian_yo_grammar(accented)

    @classmethod
    def _process_single_segment(cls, seg: str, active_key: str, restore_yo: bool) -> str:
        if active_key == "accentik":
            try:
                return cls._process_with_accentik(seg, restore_yo=restore_yo)
            except Exception as exc:
                print(f"[Accentizer] Ошибка Accentik ({exc}), переключение на резервный RUAccent...")
                try:
                    return cls._process_with_ruaccent(seg)
                except Exception as exc2:
                    print(f"[Accentizer] Ошибка RUAccent: {exc2}")
                    return seg
        else:
            try:
                return cls._process_with_ruaccent(seg)
            except Exception as exc:
                print(f"[Accentizer] Ошибка RUAccent ({exc}), переключение на Accentik...")
                try:
                    return cls._process_with_accentik(seg, restore_yo=restore_yo)
                except Exception as exc2:
                    print(f"[Accentizer] Ошибка Accentik: {exc2}")
                    return seg

    def process(self, text: str, force: bool = False) -> str:
        if not text or not text.strip():
            return text

        active_key = self.get_active_engine_key()
        if active_key == "ruaccent" and not self.is_ruaccent_downloaded() and self.is_accentik_downloaded():
            active_key = "accentik"

        parts = _SENT_SPLIT_ACCENT_RE.split(text)
        out_parts: List[str] = []

        for idx, part in enumerate(parts):
            if idx % 2 == 1 or not part.strip():
                out_parts.append(part)
                continue

            already_acc = self.is_sentence_already_accented(part)
            if already_acc and not force:
                out_parts.append(self.fix_russian_yo_grammar(part))
            elif already_acc and force:
                out_parts.append(self._process_single_segment(part, active_key, restore_yo=False))
            else:
                out_parts.append(self._process_single_segment(part, active_key, restore_yo=True))

        return "".join(out_parts)


class LongTextProcessor:
    ROLE_LINE_REGEX = re.compile(r"^\s*\[([^\]\|]+?)(?:\s*\|\s*([^\]]+?))?\]\s*:\s*(.+)$")
    INLINE_EMOTION_REGEX = re.compile(r"^\s*\[([^\]]+?)\]\s*(.+)$")

    def __init__(self):
        self.accentizer = RussianAccentizer()

    @staticmethod
    def _is_known_emotion_tag(tag: str, extra_emotions: Optional[Set[str]] = None) -> bool:
        t = tag.strip().lower()
        if not t or t.isdigit() or len(t) > 40:
            return False
        if t.startswith(("emo:", "эмоция:", "тон:")):
            return True

        known_tokens = {
            "neutral", "combat", "whisper", "angry", "happy", "pain", "sad",
            "по умолчанию", "нейтрально", "бой", "крик", "шёпот", "шепот",
            "злость", "гнев", "радость", "веселье", "боль", "ранение", "грусть", "печаль",
        }
        for cat in DEFAULT_EMOTION_CATEGORIES:
            cat_l = cat.lower()
            known_tokens.add(cat_l)
            for sub in re.split(r"[/\(\)\s,]+", cat_l):
                if len(sub) >= 3:
                    known_tokens.add(sub)
        if extra_emotions:
            for e in extra_emotions:
                if e:
                    known_tokens.add(e.strip().lower())

        return any(t == k or k in t for k in known_tokens)

    @staticmethod
    def apply_lexicon_rules(text: str, rules: Optional[List[Dict]] = None) -> str:
        if not rules or not text:
            return text
        for rule in rules:
            if not rule.get("enabled", 1):
                continue
            pat = str(rule.get("word_pattern", "")).strip()
            repl = str(rule.get("replacement_text", "")).strip()
            if not pat or not repl or len(pat) > 256:
                continue
            flags = 0 if rule.get("case_sensitive") else re.IGNORECASE
            try:
                if rule.get("is_regex"):
                    if _REDOS_SUSPECT_RE.search(pat):
                        continue
                    if len(text) <= 100_000:
                        text = re.sub(pat, repl, text, flags=flags)
                else:
                    escaped = re.escape(pat)
                    text = re.sub(
                        rf"{_WB_LEFT}{escaped}{_WB_RIGHT}",
                        lambda _m, r=repl: r,
                        text,
                        flags=flags,
                    )
            except Exception:
                continue
        return text

    @classmethod
    def clean_text(
        cls,
        text: str,
        normalize_numbers: bool = True,
        lexicon_rules: Optional[List[Dict]] = None,
    ) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = text.replace("«", '"').replace("»", '"').replace("“", '"').replace("”", '"')
        text = text.replace("—", " - ").replace("–", " - ").replace("−", " - ")
        text = re.sub(r"\.{3,}", "…", text)
        if lexicon_rules:
            text = cls.apply_lexicon_rules(text, lexicon_rules)
        if normalize_numbers:
            text = RussianNumberNormalizer.normalize(text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def estimate_speech_duration_minutes(text: str) -> float:
        clean = re.sub(r"\s+", " ", text).strip()
        if not clean:
            return 0.0
        return round(len(clean) / 850.0, 1)

    @staticmethod
    def count_words(text: str) -> int:
        words = re.findall(r"\S+", text)
        return len(words)

    @classmethod
    def extract_speakers_from_script(cls, raw_text: str) -> List[str]:
        speakers: List[str] = []
        seen = set()
        for line in raw_text.splitlines():
            m = cls.ROLE_LINE_REGEX.match(line.strip())
            if m:
                sp = m.group(1).strip()
                if sp and sp.lower() not in seen:
                    seen.add(sp.lower())
                    speakers.append(sp)
        return speakers

    @staticmethod
    def _protect_abbreviations(text: str) -> str:
        text = _INITIALS_RE.sub(rf"\1{_DOT_PLACEHOLDER} \2{_DOT_PLACEHOLDER} ", text)
        text = _SINGLE_INITIAL_RE.sub(rf"\1{_DOT_PLACEHOLDER} ", text)
        text = _ABBR_DOT_RE.sub(rf"\1{_DOT_PLACEHOLDER}", text)
        return text

    @staticmethod
    def _restore_abbreviations(text: str) -> str:
        return text.replace(_DOT_PLACEHOLDER, ".")

    @classmethod
    def _unwrap_soft_linebreaks(cls, raw_text: str, multi_speaker_mode: bool = False) -> List[str]:
        blocks = re.split(r"\n\s*\n", raw_text.replace("\r\n", "\n").replace("\r", "\n"))
        paragraphs: List[str] = []

        for block in blocks:
            lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
            if not lines:
                continue

            buf = ""
            for ln in lines:
                is_role_or_dialog = bool(
                    (multi_speaker_mode and cls.ROLE_LINE_REGEX.match(ln))
                    or ln.startswith(("-", "—", "–", "["))
                )
                if not buf:
                    buf = ln
                elif is_role_or_dialog or buf[-1] in '.!?…:"»':
                    paragraphs.append(buf)
                    buf = ln
                else:
                    buf = f"{buf} {ln}"
            if buf:
                paragraphs.append(buf)

        return paragraphs

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        parts: List[str] = []
        start = 0
        for m in _SENT_BOUNDARY_RE.finditer(text):
            seg = text[start: m.end(1)].strip()
            if seg:
                parts.append(seg)
            start = m.end()
        tail = text[start:].strip()
        if tail:
            parts.append(tail)
        return parts

    def _split_paragraph_text(
        self,
        paragraph: str,
        max_chars: int,
        min_chars: int,
    ) -> List[Tuple[str, bool]]:
        protected = self._protect_abbreviations(paragraph)
        sentences_raw = self._split_sentences(protected)
        sentences = [self._restore_abbreviations(s).strip() for s in sentences_raw if s and s.strip()]

        current_buf = ""
        p_chunks: List[Tuple[str, bool]] = []

        for sent in sentences:
            if not sent:
                continue

            if len(sent) > max_chars:
                if current_buf:
                    p_chunks.append((current_buf.strip(), False))
                    current_buf = ""
                sub_clauses = re.split(r"(?<=[,;:])\s+|(?=\s+-\s+)", sent)
                sub_buf = ""
                for clause_idx, clause in enumerate(sub_clauses):
                    clause = clause.strip()
                    if not clause:
                        continue
                    is_last_clause = (clause_idx == len(sub_clauses) - 1)
                    if not sub_buf:
                        sub_buf = clause
                    elif len(sub_buf) + len(clause) + 1 <= max_chars:
                        sub_buf = f"{sub_buf} {clause}"
                    else:
                        p_chunks.append((sub_buf.strip(), True))
                        sub_buf = clause

                    while len(sub_buf) > max_chars:
                        split_pos = sub_buf.rfind(" ", 0, max_chars)
                        if split_pos <= 0:
                            split_pos = max_chars
                        p_chunks.append((sub_buf[:split_pos].strip(), True))
                        sub_buf = sub_buf[split_pos:].strip()

                    if is_last_clause and sub_buf:
                        current_buf = sub_buf.strip()
                        sub_buf = ""
                if sub_buf:
                    current_buf = sub_buf.strip()
            else:
                if not current_buf:
                    current_buf = sent
                elif len(current_buf) + len(sent) + 1 <= max_chars:
                    current_buf = f"{current_buf} {sent}"
                else:
                    p_chunks.append((current_buf.strip(), False))
                    current_buf = sent

        if current_buf:
            p_chunks.append((current_buf.strip(), False))
        merge_headroom = 18 if max_chars <= 160 else 25
        merged_p_chunks: List[Tuple[str, bool]] = []
        for ch_text, is_clause in p_chunks:
            if (
                merged_p_chunks
                and len(ch_text) < min_chars
                and len(merged_p_chunks[-1][0]) + len(ch_text) + 1 <= max_chars + merge_headroom
            ):
                prev_text, _ = merged_p_chunks[-1]
                merged_p_chunks[-1] = (f"{prev_text} {ch_text}", is_clause)
            else:
                merged_p_chunks.append((ch_text, is_clause))

        return merged_p_chunks

    def split_into_chunks(
        self,
        raw_text: str,
        max_chars: int = CHUNK_MAX_CHARS,
        min_chars: int = CHUNK_MIN_CHARS,
        apply_accents: bool = False,
        multi_speaker_mode: bool = False,
        default_emotion: str = DEFAULT_EMOTION_CATEGORIES[0],
        lexicon_rules: Optional[List[Dict]] = None,
        merge_soft_linebreaks: bool = True,
        allowed_emotions: Optional[Set[str]] = None,
    ) -> List[TextChunk]:
        if not raw_text or not raw_text.strip():
            return []

        if merge_soft_linebreaks:
            raw_lines = self._unwrap_soft_linebreaks(raw_text, multi_speaker_mode=multi_speaker_mode)
        else:
            raw_lines = [p.strip() for p in raw_text.replace("\r\n", "\n").split("\n") if p.strip()]

        chunks: List[TextChunk] = []
        chunk_idx = 0
        active_speaker = ""
        active_emotion = default_emotion

        for line in raw_lines:
            speaker = active_speaker
            emotion = active_emotion
            content = line

            if multi_speaker_mode:
                role_match = self.ROLE_LINE_REGEX.match(line)
                if role_match:
                    speaker = role_match.group(1).strip()
                    emotion = (role_match.group(2) or default_emotion).strip()
                    content = role_match.group(3).strip()
                    active_speaker = speaker
                    active_emotion = emotion
            else:
                emo_match = self.INLINE_EMOTION_REGEX.match(line)
                if emo_match and ":" not in emo_match.group(1):
                    candidate_tag = emo_match.group(1).strip()
                    if self._is_known_emotion_tag(candidate_tag, extra_emotions=allowed_emotions):
                        emotion = re.sub(r"^(?:emo|эмоция|тон)\s*:\s*", "", candidate_tag, flags=re.IGNORECASE).strip()
                        content = emo_match.group(2).strip()
                    elif candidate_tag.isdigit():
                        content = emo_match.group(2).strip()

            cleaned_content = self.clean_text(content, normalize_numbers=True, lexicon_rules=lexicon_rules)
            if not cleaned_content:
                continue

            merged_p_chunks = self._split_paragraph_text(cleaned_content, max_chars, min_chars)
            cleaned_p_chunks: List[Tuple[str, bool]] = []
            for raw_ch_text, is_clause in merged_p_chunks:
                ch_text = re.sub(r"[,;:\-—]+\s*$", "", raw_ch_text.strip()).strip()
                if ch_text:
                    cleaned_p_chunks.append((ch_text, is_clause))

            for i, (ch_text, is_clause) in enumerate(cleaned_p_chunks):
                is_para_end = (i == len(cleaned_p_chunks) - 1)
                effective_clause_break = bool(is_clause and not is_para_end)
                if not effective_clause_break and ch_text[-1] not in '.!?…"\'»)]':
                    ch_text += "."
                if apply_accents:
                    ch_text = self.accentizer.process(ch_text)

                chunks.append(
                    TextChunk(
                        index=chunk_idx,
                        text=ch_text,
                        is_paragraph_end=is_para_end,
                        speaker_name=speaker,
                        emotion_category=emotion,
                        is_clause_break=effective_clause_break,
                    )
                )
                chunk_idx += 1

        return chunks


# ===========================================================================
# Smart Accent View — визуальное представление ударений (КАПС + подсветка)
# и двусторонний маппинг позиций курсора между форматами RAW (+) и PREVIEW.
# ===========================================================================

_RU_VOWELS_SET = frozenset("АЕЁИОУЫЭЮЯаеёиоуыэюя")
_INLINE_BRACKET_TAG_RE = re.compile(r"\[[^\]\n]+\]")


@dataclass
class AccentPreviewData:
    preview_text: str
    clean_text: str
    stress_positions_in_preview: List[Tuple[int, bool]]
    bracket_spans_in_preview: List[Tuple[int, int]]
    raw_to_preview: List[int]
    preview_to_raw: List[int]
    stress_count: int


def _iter_protected_bracket_spans(text: str) -> List[Tuple[int, int]]:
    if "[" not in text:
        return []
    return [(m.start(), m.end()) for m in _INLINE_BRACKET_TAG_RE.finditer(text)]


def find_stress_plus_positions(raw_text: str) -> Set[int]:
    """Возвращает индексы знаков '+', обозначающих ударение перед русской гласной
    вне тегов в квадратных скобках ([Персонаж | Эмоция])."""
    if not raw_text or "+" not in raw_text:
        return set()

    protected_spans = _iter_protected_bracket_spans(raw_text)
    span_idx = 0
    num_spans = len(protected_spans)
    n = len(raw_text)
    positions: Set[int] = set()

    i = 0
    while i < n - 1:
        if span_idx < num_spans and i >= protected_spans[span_idx][0]:
            if i < protected_spans[span_idx][1]:
                i = protected_spans[span_idx][1]
                span_idx += 1
                continue
            span_idx += 1
            continue

        if raw_text[i] == "+" and raw_text[i + 1] in _RU_VOWELS_SET:
            positions.add(i)
            i += 2
            continue
        i += 1

    return positions


def has_stress_marks(raw_text: str) -> bool:
    """Быстрая проверка, содержит ли текст хотя бы одно ударение '+' перед русской гласной."""
    if not raw_text or "+" not in raw_text:
        return False

    protected_spans = _iter_protected_bracket_spans(raw_text)
    span_idx = 0
    num_spans = len(protected_spans)
    n = len(raw_text)

    i = 0
    while i < n - 1:
        if span_idx < num_spans and i >= protected_spans[span_idx][0]:
            if i < protected_spans[span_idx][1]:
                i = protected_spans[span_idx][1]
                span_idx += 1
                continue
            span_idx += 1
            continue

        if raw_text[i] == "+" and raw_text[i + 1] in _RU_VOWELS_SET:
            return True
        i += 1

    return False


def strip_stress_marks(raw_text: str) -> str:
    """Удаляет только знаки ударения '+' перед русскими гласными (вне тегов [...]),
    сохраняя исходный регистр букв, знаки вроде '18+' / 'C++' и теги ролей."""
    if not raw_text or "+" not in raw_text:
        return raw_text

    stress_pos = find_stress_plus_positions(raw_text)
    if not stress_pos:
        return raw_text

    return "".join(ch for idx, ch in enumerate(raw_text) if idx not in stress_pos)


def build_accent_preview_data(raw_text: str) -> AccentPreviewData:
    """Строит структуру визуального предпросмотра (без '+', ударные в ВЕРХНЕМ РЕГИСТРЕ),
    чистый текст (оригинальный регистр без '+') и точные таблицы индексов raw <-> preview за O(N)."""
    if not raw_text:
        return AccentPreviewData(
            preview_text="",
            clean_text="",
            stress_positions_in_preview=[],
            bracket_spans_in_preview=[],
            raw_to_preview=[0],
            preview_to_raw=[0],
            stress_count=0,
        )

    protected_spans = _iter_protected_bracket_spans(raw_text)
    span_idx = 0
    num_spans = len(protected_spans)
    n = len(raw_text)

    out_chars: List[str] = []
    clean_chars: List[str] = []
    stress_in_preview: List[Tuple[int, bool]] = []
    brackets_in_preview: List[Tuple[int, int]] = []
    raw_to_preview: List[int] = [0] * (n + 1)
    preview_to_raw: List[int] = []

    p_idx = 0
    i = 0
    while i < n:
        if span_idx < num_spans and i == protected_spans[span_idx][0]:
            b_start, b_end = protected_spans[span_idx]
            span_idx += 1
            p_b_start = p_idx
            for j in range(b_start, b_end):
                raw_to_preview[j] = p_idx
                preview_to_raw.append(j)
                ch_tag = raw_text[j]
                out_chars.append(ch_tag)
                clean_chars.append(ch_tag)
                p_idx += 1
            brackets_in_preview.append((p_b_start, p_idx))
            i = b_end
            continue

        ch = raw_text[i]
        if ch == "+" and (i + 1) < n and raw_text[i + 1] in _RU_VOWELS_SET:
            vowel = raw_text[i + 1]
            was_upper = vowel.isupper()
            raw_to_preview[i] = p_idx
            raw_to_preview[i + 1] = p_idx
            # Начало ударной буквы в preview указывает на '+' в raw,
            # чтобы выделение слова/буквы целиком захватывало знак ударения.
            preview_to_raw.append(i)
            out_chars.append(vowel.upper())
            clean_chars.append(vowel)
            stress_in_preview.append((p_idx, was_upper))
            p_idx += 1
            i += 2
            continue

        raw_to_preview[i] = p_idx
        preview_to_raw.append(i)
        out_chars.append(ch)
        clean_chars.append(ch)
        p_idx += 1
        i += 1

    raw_to_preview[n] = p_idx
    preview_to_raw.append(n)

    return AccentPreviewData(
        preview_text="".join(out_chars),
        clean_text="".join(clean_chars),
        stress_positions_in_preview=stress_in_preview,
        bracket_spans_in_preview=brackets_in_preview,
        raw_to_preview=raw_to_preview,
        preview_to_raw=preview_to_raw,
        stress_count=len(stress_in_preview),
    )


def map_preview_index_to_raw(raw_text: str, preview_index: int) -> int:
    data = build_accent_preview_data(raw_text)
    if preview_index <= 0:
        return 0
    if preview_index >= len(data.preview_to_raw):
        return len(raw_text)
    return data.preview_to_raw[preview_index]


def map_raw_index_to_preview(raw_text: str, raw_index: int) -> int:
    data = build_accent_preview_data(raw_text)
    if raw_index <= 0:
        return 0
    if raw_index >= len(data.raw_to_preview):
        return len(data.preview_text)
    return data.raw_to_preview[raw_index]


def render_accented_html(
    raw_text: str,
    accent_color: str = "#60a5fa",
    cap_color: str = "#60a5fa",
    tag_color: str = "#a78bfa",
) -> str:
    """Рендерит текст с ударениями '+' в безопасный HTML для предпросмотра:
    ударные строчные -> КАПС + цвет + bold; ударные заглавные (+Утро, СШ+А) ->
    цвет + bold + подчёркивание; теги [Персонаж | Эмоция] -> нейтральный акцент."""
    if not raw_text:
        return '<div style="white-space: pre-wrap;"></div>'

    data = build_accent_preview_data(raw_text)
    text = data.preview_text
    stress_map = dict(data.stress_positions_in_preview)
    bracket_starts = {s: e for s, e in data.bracket_spans_in_preview}

    parts: List[str] = ['<div style="white-space: pre-wrap;">']
    buf: List[str] = []

    def _flush_buf() -> None:
        if buf:
            parts.append(html.escape("".join(buf)))
            buf.clear()

    n = len(text)
    i = 0
    while i < n:
        if i in bracket_starts:
            _flush_buf()
            b_end = bracket_starts[i]
            escaped_tag = html.escape(text[i:b_end])
            parts.append(
                f'<span style="color: {tag_color}; font-weight: 600;">{escaped_tag}</span>'
            )
            i = b_end
            continue

        if i in stress_map:
            _flush_buf()
            ch_esc = html.escape(text[i])
            if stress_map[i]:
                parts.append(
                    f'<span style="color: {cap_color}; font-weight: 700; '
                    f'text-decoration: underline; background-color: rgba(96, 165, 250, 0.15);">'
                    f'{ch_esc}</span>'
                )
            else:
                parts.append(
                    f'<span style="color: {accent_color}; font-weight: 700;">{ch_esc}</span>'
                )
            i += 1
            continue

        buf.append(text[i])
        i += 1

    _flush_buf()
    parts.append("</div>")
    return "".join(parts)
