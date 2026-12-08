import csv
import gc
import hashlib
import io
import json
import re
import shutil
import threading
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import numpy as np
import soundfile as sf
import torch

from config import (
    DEFAULT_CFG_STRENGTH,
    DEFAULT_EMOTION_CATEGORIES,
    DEFAULT_SAMPLE_RATE,
    TEMP_DIR,
)
from core.asr_engine import ASREngine
from core.audio_matching import AudioMatcherAndExporter
from core.audio_processor import AudioPreprocessor
from core.text_processor import RussianAccentizer
from core.tts_engines import (
    F5TTSRussianEngine,
    LongFormSynthesizer,
    _time_stretch_pitch_preserving,
)
from database import DatabaseManager

try:
    from ui.dialogs.error_dialog import format_exception_report
except ImportError:
    def format_exception_report(context_title: str, exc: BaseException, tb_str: str = "") -> Tuple[str, str]:
        if not tb_str:
            tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        msg = f"{exc.__class__.__name__}: {exc}"
        return msg, f"Context: {context_title}\n{msg}\n\n{tb_str}"


GAME_AUDIO_EXTENSIONS = {".wav", ".ogg", ".flac", ".mp3", ".m4a"}

_EXACT_HEADER_NAMES = {
    "id", "line_id", "string_id", "stringid", "file", "filename", "audio", "wav", "path",
    "text", "ru", "ru_text", "translation", "subtitle", "subtitles",
    "orig", "orig_text", "en", "en_text", "source",
    "speaker", "character", "actor", "voice", "emotion",
    "файл", "текст", "перевод", "персонаж", "оригинал", "эмоция", "субтитры",
}

_WIN_UNSAFE_CHARS_RE = re.compile(r'[<>:"|?*\x00-\x1f]')


class GameModLocalizationEngine:
    SAMPLE_LOCALIZATION_FIELDS: Tuple[str, ...] = (
        "id",
        "character",
        "ru_text",
        "orig_text",
        "emotion",
    )

    def __init__(self, db: DatabaseManager, synthesizer: LongFormSynthesizer):
        self.db = db
        self.synthesizer = synthesizer
        self.asr = ASREngine(model_size=db.get_setting("whisper_size", "small"))
        self._stop_requested = False
        self._cancel_event = threading.Event()
        self.last_line_error_summary: str = ""
        self.last_line_error_log: str = ""

    def request_stop(self) -> None:
        self._stop_requested = True
        self._cancel_event.set()
        self.synthesizer.cancel()

    @staticmethod
    def activate_selected_take(
        db: DatabaseManager,
        line_db_id: int,
        take_idx: int,
        take_path_str: str,
        all_lines: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Path]:
        """
        Делает выбранный дубль активным для игры: копирует файл дубля (_takeN)
        поверх целевого игрового пути реплики и обновляет запись в БД.
        """
        take_src = Path(take_path_str)
        if not take_src.exists():
            return None

        target_line: Optional[Dict[str, Any]] = None
        if all_lines:
            for ln in all_lines:
                if int(ln.get("id", -1)) == int(line_db_id):
                    target_line = ln
                    break

        primary_path = Path(target_line["output_path"]) if (target_line and target_line.get("output_path")) else take_src
        # Если в output_path записан _takeN, вычисляем базовое игровое имя файла без суффикса _takeN
        stem_clean = re.sub(r"_take\d+$", "", primary_path.stem)
        game_target_path = primary_path.parent / f"{stem_clean}{primary_path.suffix}"

        try:
            if take_src.resolve() != game_target_path.resolve():
                shutil.copy2(take_src, game_target_path)
        except Exception:
            game_target_path = take_src

        takes_list = target_line.get("takes", []) if target_line else [str(take_src)]
        dur = float(target_line.get("duration_sec") or 0.0) if target_line else 0.0
        s_hash = str(target_line.get("synth_hash") or "") if target_line else ""

        db.update_mod_line_result(
            line_db_id=int(line_db_id),
            status="completed",
            output_path=str(game_target_path),
            duration_sec=dur,
            takes_paths=takes_list,
            selected_take=int(take_idx),
            synth_hash=s_hash,
        )
        return game_target_path

    @staticmethod
    def _strip_known_audio_ext(name_or_id: str) -> str:
        s = name_or_id.strip()
        low = s.lower()
        for ext in GAME_AUDIO_EXTENSIONS:
            if low.endswith(ext) and len(s) > len(ext):
                return s[: -len(ext)]
        return s

    @classmethod
    def _sanitize_relative_output_path(cls, rel_path_str: str, default_ext: str = "wav") -> str:
        raw = (rel_path_str or "line").strip().replace("\\", "/")
        parts = [p.strip() for p in raw.split("/") if p.strip() and p.strip() not in (".", "..")]
        if not parts:
            parts = ["line"]
        safe_parts: List[str] = []
        for idx, part in enumerate(parts):
            cleaned = _WIN_UNSAFE_CHARS_RE.sub("_", part).rstrip(". ")
            if not cleaned:
                cleaned = f"part_{idx}"
            safe_parts.append(cleaned)

        last = cls._strip_known_audio_ext(safe_parts[-1])
        ext = default_ext.lstrip(".") or "wav"
        safe_parts[-1] = f"{last}.{ext}"
        return "/".join(safe_parts)

    @staticmethod
    def _decode_table_bytes(table_path: Path) -> str:
        raw_bytes = table_path.read_bytes()
        if not raw_bytes:
            return ""
        for enc in ("utf-8-sig", "utf-8", "cp1251", "utf-16", "cp1252"):
            try:
                return raw_bytes.decode(enc)
            except UnicodeDecodeError:
                continue
        raise ValueError(
            f"Не удалось распознать кодировку файла «{table_path.name}». Сохраните таблицу в UTF-8 или Windows-1251."
        )

    @classmethod
    def index_game_audio_folder(cls, orig_audio_dir: Path) -> Dict[str, Path]:
        index: Dict[str, Path] = {}
        ambiguous_short_keys: Set[str] = set()
        if not orig_audio_dir or not orig_audio_dir.exists():
            return index

        files = sorted(
            p for p in orig_audio_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in GAME_AUDIO_EXTENSIONS
        )
        for p in files:
            stem_k = p.stem.lower()
            name_k = p.name.lower()
            parent_stem_k = f"{p.parent.name.lower()}/{stem_k}"
            parent_name_k = f"{p.parent.name.lower()}/{name_k}"

            index.setdefault(parent_stem_k, p)
            index.setdefault(parent_name_k, p)

            if stem_k in index and index[stem_k] != p:
                ambiguous_short_keys.add(stem_k)
            else:
                index[stem_k] = p

            if name_k in index and index[name_k] != p:
                ambiguous_short_keys.add(name_k)
            else:
                index[name_k] = p

        for p in files:
            try:
                rel = p.relative_to(orig_audio_dir).as_posix().lower()
                index[rel] = p
                index[cls._strip_known_audio_ext(rel)] = p
            except Exception:
                pass

        if ambiguous_short_keys:
            print(
                f"[ModLocalization] Внимание: обнаружено {len(ambiguous_short_keys)} одноимённых аудиофайлов "
                f"в разных подпапках. Приоритет отдан относительному пути и папке персонажа."
            )
        return index

    @classmethod
    def _match_audio_from_index(
        cls,
        audio_index: Dict[str, Path],
        line_id: str,
        char_name: str = "",
    ) -> Optional[Path]:
        if not audio_index or not line_id:
            return None
        lid_norm = line_id.strip().replace("\\", "/").lower()
        lid_no_ext = cls._strip_known_audio_ext(lid_norm)

        if lid_norm in audio_index:
            return audio_index[lid_norm]
        if lid_no_ext in audio_index:
            return audio_index[lid_no_ext]

        if char_name:
            ch_low = char_name.strip().lower()
            cand1 = f"{ch_low}/{lid_norm}"
            cand2 = f"{ch_low}/{lid_no_ext}"
            if cand1 in audio_index:
                return audio_index[cand1]
            if cand2 in audio_index:
                return audio_index[cand2]

        return None

    @staticmethod
    def _pick_sample_emotion(keywords: Tuple[str, ...], fallback_idx: int = 0) -> str:
        if not DEFAULT_EMOTION_CATEGORIES:
            return "Neutral"
        for cat in DEFAULT_EMOTION_CATEGORIES:
            low = str(cat).lower()
            if any(kw in low for kw in keywords):
                return str(cat)
        if 0 <= fallback_idx < len(DEFAULT_EMOTION_CATEGORIES):
            return str(DEFAULT_EMOTION_CATEGORIES[fallback_idx])
        return str(DEFAULT_EMOTION_CATEGORIES[0])

    @classmethod
    def build_sample_localization_rows(cls) -> List[Dict[str, str]]:
        """Возвращает 3 эталонные строки-примера таблицы локализации для новичков."""
        emo_neutral = (
            str(DEFAULT_EMOTION_CATEGORIES[0]) if DEFAULT_EMOTION_CATEGORIES else "Neutral"
        )
        emo_combat = cls._pick_sample_emotion(
            ("бой", "combat", "крик", "shout", "angry", "зло", "гнев"),
            fallback_idx=1,
        )
        emo_whisper = cls._pick_sample_emotion(
            ("шёпот", "шепот", "whisper", "тихо", "stealth"),
            fallback_idx=2,
        )
        return [
            {
                "id": "dialogs/guard_001.wav",
                "character": "Стражник",
                "ru_text": "Приветствую, путник! Покажи пропуск у ворот, и можешь проходить в город.",
                "orig_text": "Greetings, traveler! Show your pass at the gate, and you may enter the city.",
                "emotion": emo_neutral,
            },
            {
                "id": "combat/hero_attack_02.wav",
                "character": "Герой",
                "ru_text": "В укрытие! Они обходят нас с фланга, прикройте меня!",
                "orig_text": "Take cover! They're flanking us, cover me!",
                "emotion": emo_combat,
            },
            {
                "id": "stealth_whisper_03",
                "character": "Разведчик",
                "ru_text": "Тише... Кажется, за дверью з+амка кто-то есть. Не шуми.",
                "orig_text": "Quiet... I think someone is behind the castle door. Don't make a sound.",
                "emotion": emo_whisper,
            },
        ]

    @classmethod
    def export_sample_localization_file(cls, target_path: Path) -> Path:
        """
        Создаёт готовый файл-шаблон таблицы локализации (.csv или .json)
        с корректными заголовками и 3 примерами строк для быстрого старта.
        CSV сохраняется в кодировке UTF-8 (с BOM) и разделителем ';' для
        корректного открытия в Excel и безопасного редактирования русского текста с запятыми.
        """
        out_path = Path(target_path)
        suffix = out_path.suffix.lower()
        if suffix not in (".csv", ".json"):
            out_path = out_path.with_suffix(".csv")
            suffix = ".csv"

        out_path.parent.mkdir(parents=True, exist_ok=True)
        sample_rows = cls.build_sample_localization_rows()

        if suffix == ".json":
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(sample_rows, f, ensure_ascii=False, indent=2)
                f.write("\n")
        else:
            with out_path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=list(cls.SAMPLE_LOCALIZATION_FIELDS),
                    delimiter=";",
                    quoting=csv.QUOTE_MINIMAL,
                )
                writer.writeheader()
                writer.writerows(sample_rows)

        return out_path

    @classmethod
    def parse_localization_file(
        cls,
        table_path: Path,
        orig_audio_dir: Optional[Path] = None,
        profiles: Optional[List[Dict]] = None,
        estimate_emotions: bool = False,
    ) -> List[Dict[str, Any]]:
        audio_index = cls.index_game_audio_folder(orig_audio_dir) if orig_audio_dir else {}
        profile_map: Dict[str, int] = {}
        if profiles:
            for p in profiles:
                profile_map[p["name"].strip().lower()] = int(p["id"])

        rows_data: List[Dict[str, str]] = []
        suffix = table_path.suffix.lower()
        content = cls._decode_table_bytes(table_path)
        if not content.strip():
            return []

        if suffix == ".json":
            raw = json.loads(content)
            if isinstance(raw, dict):
                if "entries" in raw and isinstance(raw["entries"], list):
                    rows_data = [
                        {str(k).strip().lower(): str(v) for k, v in item.items()}
                        for item in raw["entries"]
                        if isinstance(item, dict)
                    ]
                else:
                    for k, v in raw.items():
                        if isinstance(v, str):
                            rows_data.append({"id": str(k), "ru_text": v})
                        elif isinstance(v, dict):
                            d = {str(dk).strip().lower(): str(dv) for dk, dv in v.items()}
                            d.setdefault("id", str(k))
                            rows_data.append(d)
            elif isinstance(raw, list):
                rows_data = [
                    {str(k).strip().lower(): str(v) for k, v in item.items()}
                    for item in raw
                    if isinstance(item, dict)
                ]
        else:
            first_non_empty = ""
            for ln in content.splitlines():
                if ln.strip():
                    first_non_empty = ln
                    break
            delimiter = (
                "\t"
                if "\t" in first_non_empty
                else ("|" if "|" in first_non_empty else (";" if ";" in first_non_empty else ","))
            )
            reader = csv.reader(io.StringIO(content, newline=""), delimiter=delimiter)
            all_rows = [r for r in reader if any(cell.strip() for cell in r)]
            if not all_rows:
                return []

            header_low = [c.strip().lower() for c in all_rows[0]]
            has_header = any(col_name in _EXACT_HEADER_NAMES for col_name in header_low)
            start_row = 1 if has_header else 0

            for r_idx, r in enumerate(all_rows[start_row:], start=1):
                if has_header:
                    row_dict = {
                        header_low[i]: r[i].strip()
                        for i in range(min(len(header_low), len(r)))
                    }
                    rows_data.append(row_dict)
                else:
                    if len(r) == 1:
                        rows_data.append({"id": f"line_{r_idx:04d}", "ru_text": r[0].strip()})
                    elif len(r) == 2:
                        rows_data.append({"id": r[0].strip(), "ru_text": r[1].strip()})
                    else:
                        rows_data.append(
                            {
                                "id": r[0].strip(),
                                "character": r[1].strip(),
                                "ru_text": r[2].strip(),
                                "orig_text": r[3].strip() if len(r) > 3 else "",
                            }
                        )

        eager_emotion_eval = estimate_emotions or (len(rows_data) <= 150)
        parsed_lines: List[Dict[str, Any]] = []

        for idx, rd in enumerate(rows_data, start=1):
            line_id = (
                rd.get("id")
                or rd.get("line_id")
                or rd.get("string_id")
                or rd.get("stringid")
                or rd.get("file")
                or rd.get("filename")
                or rd.get("audio")
                or rd.get("wav")
                or rd.get("path")
                or rd.get("файл")
                or f"line_{idx:04d}"
            ).strip()

            ru_text = (
                rd.get("ru_text")
                or rd.get("ru")
                or rd.get("text")
                or rd.get("translation")
                or rd.get("subtitle")
                or rd.get("subtitles")
                or rd.get("текст")
                or rd.get("перевод")
                or rd.get("субтитры")
                or ""
            ).strip()
            if not ru_text:
                continue

            char_name = (
                rd.get("character")
                or rd.get("speaker")
                or rd.get("actor")
                or rd.get("voice")
                or rd.get("персонаж")
                or ""
            ).strip()

            orig_text = (
                rd.get("orig_text")
                or rd.get("en_text")
                or rd.get("en")
                or rd.get("orig")
                or rd.get("source")
                or rd.get("оригинал")
                or ""
            ).strip()

            matched_audio = cls._match_audio_from_index(audio_index, line_id, char_name)
            orig_audio_str = str(matched_audio) if matched_audio else ""
            if matched_audio and orig_audio_dir and orig_audio_dir.exists():
                try:
                    rel_audio_str = matched_audio.relative_to(orig_audio_dir).as_posix()
                except Exception:
                    rel_audio_str = matched_audio.name
            else:
                rel_audio_str = cls._sanitize_relative_output_path(line_id, "wav")

            assigned_prof_id = profile_map.get(char_name.lower()) if char_name else None
            clone_mode = "profile" if assigned_prof_id else "auto_1to1"

            emo_cat = rd.get("emotion") or rd.get("эмоция") or DEFAULT_EMOTION_CATEGORIES[0]
            if (
                eager_emotion_eval
                and emo_cat == DEFAULT_EMOTION_CATEGORIES[0]
                and matched_audio
                and matched_audio.exists()
            ):
                emo_cat = AudioPreprocessor.estimate_emotion_category(matched_audio)

            parsed_lines.append(
                {
                    "line_id": line_id,
                    "relative_audio_path": rel_audio_str,
                    "orig_audio_path": orig_audio_str,
                    "character_name": char_name,
                    "orig_text": orig_text,
                    "ru_text": ru_text,
                    "clone_mode": clone_mode,
                    "assigned_profile_id": assigned_prof_id,
                    "emotion_category": emo_cat,
                }
            )

        return parsed_lines

    @classmethod
    def build_lines_from_audio_folder_only(
        cls,
        orig_audio_dir: Path,
        estimate_emotions: bool = False,
    ) -> List[Dict[str, Any]]:
        if not orig_audio_dir or not orig_audio_dir.exists():
            return []
        files = sorted(
            p for p in orig_audio_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in GAME_AUDIO_EXTENSIONS
        )
        eager_emo = estimate_emotions or (len(files) <= 150)
        lines: List[Dict[str, Any]] = []
        for p in files:
            try:
                rel = p.relative_to(orig_audio_dir).as_posix()
            except Exception:
                rel = p.name
            txt_companion = p.with_suffix(".txt")
            ru_txt = ""
            if txt_companion.exists():
                try:
                    ru_txt = cls._decode_table_bytes(txt_companion).strip()
                except Exception:
                    ru_txt = ""

            emo_cat = (
                AudioPreprocessor.estimate_emotion_category(p)
                if eager_emo
                else DEFAULT_EMOTION_CATEGORIES[0]
            )
            lines.append(
                {
                    "line_id": cls._strip_known_audio_ext(rel),
                    "relative_audio_path": rel,
                    "orig_audio_path": str(p),
                    "character_name": p.parent.name if p.parent != orig_audio_dir else "NPC",
                    "orig_text": "",
                    "ru_text": ru_txt or "[Введите русский перевод реплики]",
                    "clone_mode": "auto_1to1",
                    "assigned_profile_id": None,
                    "emotion_category": emo_cat,
                }
            )
        return lines

    @staticmethod
    def _compute_line_synth_hash(
        line: Dict[str, Any],
        project: Dict[str, Any],
        engine_name: str,
        speed: float,
        nfe_step: int,
        cfg_strength: float,
        apply_accents: bool,
    ) -> str:
        payload = {
            "ru_text": (line.get("ru_text") or "").strip(),
            "clone_mode": line.get("clone_mode", "auto_1to1"),
            "assigned_profile_id": line.get("assigned_profile_id"),
            "orig_audio_path": line.get("orig_audio_path", ""),
            "emotion_category": line.get("emotion_category", ""),
            "engine_name": engine_name,
            "speed": round(float(speed), 3),
            "nfe_step": int(nfe_step),
            "cfg_strength": round(float(cfg_strength), 3),
            "apply_accents": bool(apply_accents),
            "mix_mode": project.get("mix_mode", "dubbing"),
            "ducking_db": round(float(project.get("ducking_db", -14.0)), 2),
            "eq_matching": bool(project.get("eq_matching", 0)),
            "vocal_isolation": bool(project.get("vocal_isolation", 0)),
            "export_sr": int(project.get("export_sr", DEFAULT_SAMPLE_RATE)),
            "export_format": str(project.get("export_format", "wav")),
            "export_channels": int(project.get("export_channels", 1)),
            "takes_count": int(project.get("takes_count", 1)),
        }
        raw_str = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw_str.encode("utf-8")).hexdigest()[:24]

    def process_mod_lines(
        self,
        project: Dict[str, Any],
        lines_to_process: List[Dict[str, Any]],
        engine_name: str = F5TTSRussianEngine.name,
        speed: float = 1.0,
        nfe_step: int = 32,
        cfg_strength: float = DEFAULT_CFG_STRENGTH,
        apply_accents: bool = True,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        line_done_callback: Optional[Callable[[int, str, str, float, List[str]], None]] = None,
    ) -> int:
        self._stop_requested = False
        self._cancel_event.clear()
        self.last_line_error_summary = ""
        self.last_line_error_log = ""

        self.asr.set_model_size(self.db.get_setting("whisper_size", "small"))
        RussianAccentizer.set_active_engine_key(self.db.get_setting("accent_model", "accentik"))

        profiles_by_id = {p["id"]: p for p in self.db.get_profiles()}
        all_profiles = list(profiles_by_id.values())
        lexicon_rules = self.db.get_pronunciation_rules(only_enabled=True)

        output_root = Path(project.get("output_dir") or (TEMP_DIR / "mod_out"))
        output_root.mkdir(parents=True, exist_ok=True)

        mix_mode = project.get("mix_mode", "dubbing")
        ducking_db = float(project.get("ducking_db", -14.0))
        eq_matching = bool(project.get("eq_matching", 0))
        vocal_isolation = bool(project.get("vocal_isolation", 0))
        export_sr = int(project.get("export_sr", DEFAULT_SAMPLE_RATE))
        export_format = str(project.get("export_format", "wav"))
        export_channels = int(project.get("export_channels", 1))
        takes_count = max(1, min(5, int(project.get("takes_count", 1))))

        total = len(lines_to_process)
        completed_count = 0

        try:
            for idx, line in enumerate(lines_to_process):
                if self._stop_requested or self._cancel_event.is_set():
                    break

                line_db_id = int(line["id"])
                line_id_str = line.get("line_id", f"line_{line_db_id}")
                ru_text = (line.get("ru_text") or "").strip()
                if not ru_text or ru_text == "[Введите русский перевод реплики]":
                    continue
                synth_hash = self._compute_line_synth_hash(
                    line, project, engine_name, speed, nfe_step, cfg_strength, apply_accents
                )
                existing_out = Path(line.get("output_path", "")) if line.get("output_path") else None
                if (
                    line.get("status") == "completed"
                    and line.get("synth_hash") == synth_hash
                    and existing_out
                    and existing_out.exists()
                ):
                    completed_count += 1
                    cached_dur = float(line.get("duration_sec") or 0.0)
                    cached_takes = line.get("takes") or [str(existing_out)]
                    if progress_callback:
                        progress_callback(
                            idx + 1,
                            total,
                            f"Пропуск (в кэше) [{idx + 1}/{total}] {line_id_str}",
                        )
                    if line_done_callback:
                        line_done_callback(
                            line_db_id,
                            "completed",
                            str(existing_out),
                            cached_dur,
                            cached_takes,
                        )
                    continue

                clean_tmp: Optional[Path] = None
                raw_synth_tmp = TEMP_DIR / f"mod_synth_{line_db_id}.wav"
                raw_take_paths: List[Path] = []

                try:
                    if progress_callback:
                        progress_callback(
                            idx,
                            total,
                            f"Озвучка реплики [{idx + 1}/{total}] {line_id_str}: «{ru_text[:45]}»...",
                        )

                    orig_audio_p = (
                        Path(line["orig_audio_path"]) if line.get("orig_audio_path") else None
                    )
                    has_orig_audio = orig_audio_p is not None and orig_audio_p.exists()

                    orig_game_wav: Optional[np.ndarray] = None
                    orig_game_sr = DEFAULT_SAMPLE_RATE
                    orig_dur_sec = 0.0
                    if has_orig_audio:
                        try:
                            orig_game_wav, orig_game_sr = AudioPreprocessor.load_audio(
                                orig_audio_p, DEFAULT_SAMPLE_RATE
                            )
                            orig_dur_sec = len(orig_game_wav) / float(orig_game_sr)
                        except Exception:
                            orig_game_wav = None
                            has_orig_audio = False

                    active_profile: Optional[Dict] = None
                    if line.get("clone_mode") == "profile" and line.get("assigned_profile_id"):
                        active_profile = profiles_by_id.get(int(line["assigned_profile_id"]))
                    if active_profile is None and has_orig_audio and orig_game_wav is not None:
                        ref_wav_for_prompt = orig_audio_p
                        wav_for_ref = orig_game_wav
                        if orig_dur_sec < 1.2 and len(wav_for_ref) > 0:
                            reps = max(2, int(np.ceil(1.8 / max(0.1, orig_dur_sec))))
                            pad_pause = np.zeros(int(DEFAULT_SAMPLE_RATE * 0.15), dtype=np.float32)
                            tiled = []
                            for _ in range(reps):
                                tiled.append(wav_for_ref)
                                tiled.append(pad_pause)
                            wav_for_ref = np.concatenate(tiled)
                            clean_tmp = TEMP_DIR / f"mod_iso_{line_db_id}.wav"
                            sf.write(str(clean_tmp), wav_for_ref, DEFAULT_SAMPLE_RATE, subtype="PCM_16")
                            ref_wav_for_prompt = clean_tmp

                        if self._stop_requested or self._cancel_event.is_set():
                            break

                        if vocal_isolation:
                            clean_tmp = TEMP_DIR / f"mod_iso_{line_db_id}.wav"
                            wav_clean = AudioPreprocessor.clean_and_normalize(
                                wav_for_ref, DEFAULT_SAMPLE_RATE, isolate_vocals=True
                            )
                            sf.write(str(clean_tmp), wav_clean, DEFAULT_SAMPLE_RATE, subtype="PCM_16")
                            ref_wav_for_prompt = clean_tmp

                        if self._stop_requested or self._cancel_event.is_set():
                            break

                        orig_transcript = (line.get("orig_text") or "").strip()
                        if not orig_transcript:
                            try:
                                orig_transcript = self.asr.transcribe(
                                    ref_wav_for_prompt, language=None
                                ).strip()
                                if orig_transcript:
                                    self.db.update_mod_line(line_db_id, orig_text=orig_transcript)
                            except Exception:
                                orig_transcript = ""
                        if not orig_transcript:
                            words_ru = ru_text.split()
                            max_fallback_words = max(2, min(len(words_ru), int(max(1.5, orig_dur_sec) * 2.5)))
                            orig_transcript = " ".join(words_ru[:max_fallback_words])

                        active_profile = {
                            "id": None,
                            "name": line.get("character_name") or line_id_str,
                            "ref_audio_path": str(ref_wav_for_prompt),
                            "ref_text": orig_transcript,
                            "finetuned_ckpt_path": "",
                            "finetuned_vocab_path": "",
                            "emotion_buckets": [],
                        }
                    elif active_profile is None and all_profiles:
                        active_profile = all_profiles[0]

                    if active_profile is None:
                        raise ValueError(
                            f"Для реплики {line_id_str} нет ни оригинального аудиофайла, ни выбранного профиля."
                        )

                    if self._stop_requested or self._cancel_event.is_set():
                        break

                    emo_cat = line.get("emotion_category") or DEFAULT_EMOTION_CATEGORIES[0]
                    if (
                        emo_cat == DEFAULT_EMOTION_CATEGORIES[0]
                        and has_orig_audio
                        and orig_audio_p is not None
                    ):
                        emo_cat = AudioPreprocessor.estimate_emotion_category(orig_audio_p)

                    safe_rel_out = self._sanitize_relative_output_path(
                        line.get("relative_audio_path") or line_id_str,
                        export_format,
                    )
                    target_out_path = output_root / safe_rel_out

                    _, _, raw_take_paths = self.synthesizer.synthesize_long_text(
                        engine_name=engine_name,
                        profile=active_profile,
                        raw_text=ru_text,
                        output_path=raw_synth_tmp,
                        speed=speed,
                        nfe_step=nfe_step,
                        cfg_strength=cfg_strength,
                        apply_accents=apply_accents,
                        use_finetuned_weights=True,
                        emotion_category=emo_cat,
                        multi_speaker_mode=False,
                        lexicon_rules=lexicon_rules,
                        takes_count=takes_count,
                        eq_reference_wav_path=(
                            orig_audio_p if (eq_matching and has_orig_audio) else None
                        ),
                        export_sr=DEFAULT_SAMPLE_RATE,
                        export_format="wav",
                        export_channels=1,
                        cancel_event=self._cancel_event,
                    )
                    if self._stop_requested or self._cancel_event.is_set() or self.synthesizer._cancel_requested:
                        break

                    final_take_paths: List[str] = []
                    primary_final_path = target_out_path
                    primary_dur = 0.0
                    timing_warn_msg = ""

                    for t_idx, raw_tp in enumerate(raw_take_paths):
                        ru_wav, ru_sr = AudioPreprocessor.load_audio(raw_tp, DEFAULT_SAMPLE_RATE)
                        if (
                            mix_mode == "dubbing"
                            and has_orig_audio
                            and orig_dur_sec >= 0.8
                            and len(ru_wav) > int(DEFAULT_SAMPLE_RATE * 0.4)
                        ):
                            ru_dur_raw = len(ru_wav) / float(ru_sr)
                            ratio = ru_dur_raw / orig_dur_sec
                            if abs(ratio - 1.0) > 0.04:
                                clamped_ratio = float(np.clip(ratio, 0.85, 1.15))
                                ru_wav = _time_stretch_pitch_preserving(
                                    ru_wav, ru_sr, speed=clamped_ratio
                                )
                                new_dur = len(ru_wav) / float(ru_sr)
                                if new_dur - orig_dur_sec > 0.35 and t_idx == 0:
                                    diff_s = new_dur - orig_dur_sec
                                    timing_warn_msg = f" (длиннее оригинала на +{diff_s:.1f} с)"

                        if mix_mode == "voiceover" and orig_game_wav is not None:
                            processed_wav = AudioMatcherAndExporter.mix_voiceover_ducking(
                                orig_game_wav=orig_game_wav,
                                orig_sr=orig_game_sr,
                                ru_tts_wav=ru_wav,
                                ru_sr=ru_sr,
                                target_sr=DEFAULT_SAMPLE_RATE,
                                ducking_db=ducking_db,
                            )
                        else:
                            processed_wav = ru_wav

                        if takes_count == 1:
                            dest_take_p = target_out_path
                        else:
                            dest_take_p = (
                                target_out_path.parent
                                / f"{target_out_path.stem}_take{t_idx + 1}.{export_format}"
                            )

                        saved_p, dur = AudioMatcherAndExporter.export_audio_file(
                            wav=processed_wav,
                            current_sr=DEFAULT_SAMPLE_RATE,
                            output_path=dest_take_p,
                            target_sr=export_sr,
                            channels=export_channels,
                            export_format=export_format,
                        )
                        final_take_paths.append(str(saved_p))
                        if t_idx == 0:
                            if takes_count > 1:
                                game_main_p = target_out_path.with_suffix(saved_p.suffix)
                                try:
                                    shutil.copy2(saved_p, game_main_p)
                                    primary_final_path = game_main_p
                                except Exception:
                                    primary_final_path = saved_p
                            else:
                                primary_final_path = saved_p
                            primary_dur = dur

                    self.db.update_mod_line_result(
                        line_db_id=line_db_id,
                        status="completed",
                        output_path=str(primary_final_path),
                        duration_sec=primary_dur,
                        takes_paths=final_take_paths,
                        selected_take=0,
                        synth_hash=synth_hash,
                    )
                    completed_count += 1

                    if timing_warn_msg and progress_callback:
                        progress_callback(
                            idx + 1,
                            total,
                            f"Готово [{idx + 1}/{total}] {line_id_str}{timing_warn_msg}",
                        )

                    if line_done_callback:
                        line_done_callback(
                            line_db_id,
                            "completed",
                            str(primary_final_path),
                            primary_dur,
                            final_take_paths,
                        )
                except InterruptedError:
                    break
                except Exception as line_exc:
                    if self._stop_requested or self._cancel_event.is_set() or self.synthesizer._cancel_requested:
                        break
                    summary, full_log = format_exception_report(
                        f"Озвучка игровой реплики «{line_id_str}»", line_exc
                    )
                    self.last_line_error_summary = summary
                    self.last_line_error_log = full_log
                    print(f"[ModLocalization] Ошибка синтеза строки {line_id_str}:\n{full_log}")
                    self.db.update_mod_line_result(
                        line_db_id=line_db_id,
                        status="failed",
                        output_path="",
                        duration_sec=0.0,
                        takes_paths=[],
                    )
                    if progress_callback:
                        progress_callback(
                            idx + 1,
                            total,
                            f"Ошибка [{idx + 1}/{total}] {line_id_str}: {summary.splitlines()[0]}",
                        )
                    if line_done_callback:
                        line_done_callback(line_db_id, "failed", "", 0.0, [])
                finally:
                    if clean_tmp is not None and clean_tmp.exists():
                        clean_tmp.unlink(missing_ok=True)
                    if raw_synth_tmp.exists():
                        raw_synth_tmp.unlink(missing_ok=True)
                    for rtp in raw_take_paths:
                        try:
                            Path(rtp).unlink(missing_ok=True)
                        except Exception:
                            pass
        finally:
            self.asr.unload()
            if vocal_isolation:
                AudioPreprocessor.unload_separator()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return completed_count