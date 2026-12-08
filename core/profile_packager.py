import json
import shutil
import time
import uuid
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config import (
    DEFAULT_EMOTION_CATEGORIES,
    PROFILES_DIR,
    PROFILE_FORMAT_VERSION,
    TEMP_DIR,
)
from database import DatabaseManager


class ProfilePackager:
    _MAX_ARCHIVE_FILES = 500
    _MAX_TOTAL_UNCOMPRESSED_BYTES = 4 * 1024 * 1024 * 1024
    _MAX_AUDIO_FILE_BYTES = 250 * 1024 * 1024
    _MAX_CKPT_FILE_BYTES = 3 * 1024 * 1024 * 1024
    _MAX_VOCAB_FILE_BYTES = 20 * 1024 * 1024

    _ALLOWED_AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3")
    _ALLOWED_CKPT_EXTS = (".safetensors",)
    _ALLOWED_VOCAB_EXTS = (".txt", ".json")

    @staticmethod
    def _safe_filename(name: str) -> str:
        cleaned = "".join(c if c.isalnum() or c in "_-" else "_" for c in name.strip())
        return cleaned or f"profile_{int(time.time())}"

    @staticmethod
    def _allocate_unique_profile_dir(base_name: str) -> Path:
        safe_folder = ProfilePackager._safe_filename(base_name)
        candidate = PROFILES_DIR / safe_folder
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate
        try:
            if not any(candidate.iterdir()):
                return candidate
        except Exception:
            pass
        unique_folder = f"{safe_folder}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
        unique_dir = PROFILES_DIR / unique_folder
        unique_dir.mkdir(parents=True, exist_ok=True)
        return unique_dir

    @staticmethod
    def _safe_resolve_inside(
        base_dir: Path,
        rel_path_str: str,
        allowed_exts: Tuple[str, ...],
        max_bytes: int,
    ) -> Optional[Path]:
        if not rel_path_str or not isinstance(rel_path_str, str):
            return None
        cleaned = rel_path_str.strip().replace("\\", "/")
        if not cleaned or cleaned.startswith("/") or ":" in cleaned or ".." in cleaned.split("/"):
            return None

        base_resolved = base_dir.resolve()
        try:
            candidate = (base_resolved / cleaned).resolve()
            if not candidate.is_relative_to(base_resolved):
                return None
        except Exception:
            return None

        if not candidate.exists() or not candidate.is_file() or candidate.is_symlink():
            return None
        if candidate.suffix.lower() not in allowed_exts:
            return None
        if candidate.stat().st_size > max_bytes or candidate.stat().st_size == 0:
            return None
        return candidate

    @classmethod
    def _validate_zip_safety(cls, zf: zipfile.ZipFile) -> None:
        infos = zf.infolist()
        if len(infos) > cls._MAX_ARCHIVE_FILES:
            raise ValueError(
                f"Архив содержит слишком много файлов ({len(infos)} > {cls._MAX_ARCHIVE_FILES})."
            )
        total_size = sum(max(0, info.file_size) for info in infos)
        if total_size > cls._MAX_TOTAL_UNCOMPRESSED_BYTES:
            raise ValueError("Превышен допустимый распакованный размер архива .vprofile (более 4 ГБ).")

    @classmethod
    def export_profile(
        cls,
        db: DatabaseManager,
        profile_id: int,
        output_archive_path: Path,
        include_finetuned: bool = True,
        include_lexicon: bool = True,
    ) -> Path:
        profile = db.get_profile_by_id(profile_id)
        if not profile:
            raise ValueError("Профиль не найден в базе данных.")

        buckets = db.get_emotion_buckets(profile_id)
        output_archive_path = Path(output_archive_path)
        if output_archive_path.suffix.lower() != ".vprofile":
            output_archive_path = output_archive_path.with_suffix(".vprofile")
        output_archive_path.parent.mkdir(parents=True, exist_ok=True)

        manifest_buckets: List[Dict] = []
        lexicon_rules: List[Dict] = []
        if include_lexicon:
            all_rules = db.get_pronunciation_rules(only_enabled=False)
            prof_name_low = profile["name"].lower()
            lexicon_rules = [
                {
                    "word_pattern": r["word_pattern"],
                    "replacement_text": r["replacement_text"],
                    "case_sensitive": bool(r["case_sensitive"]),
                    "is_regex": bool(r["is_regex"]),
                    "category": r["category"],
                }
                for r in all_rules
                if r["category"].lower() in (prof_name_low, "общий")
            ]

        with zipfile.ZipFile(str(output_archive_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
            ref_path = Path(profile["ref_audio_path"])
            if ref_path.exists():
                zf.write(str(ref_path), arcname="reference.wav")
            full_rec = ref_path.parent / "full_recording.wav"
            if full_rec.exists():
                zf.write(str(full_rec), arcname="full_recording.wav")
            refs_dir = ref_path.parent / "refs"
            if refs_dir.exists():
                for item in sorted(refs_dir.glob("*")):
                    if item.is_file() and item.suffix.lower() in (".wav", ".txt"):
                        zf.write(str(item), arcname=f"refs/{item.name}")
            for idx, b in enumerate(buckets):
                b_wav = Path(b["ref_audio_path"])
                arc_wav_name = f"emotions/emo_{idx + 1:02d}_{cls._safe_filename(b['category_name'])}.wav"
                if b_wav.exists():
                    zf.write(str(b_wav), arcname=arc_wav_name)
                    manifest_buckets.append(
                        {
                            "category_name": b["category_name"],
                            "arc_wav": arc_wav_name,
                            "ref_text": b["ref_text"],
                            "duration_sec": b.get("duration_sec", 0.0),
                            "is_default": bool(b.get("is_default", 0)),
                        }
                    )
            has_ft = False
            ckpt_arc = ""
            vocab_arc = ""
            ckpt_p = (
                Path(profile.get("finetuned_ckpt_path", ""))
                if profile.get("finetuned_ckpt_path")
                else None
            )
            vocab_p = (
                Path(profile.get("finetuned_vocab_path", ""))
                if profile.get("finetuned_vocab_path")
                else None
            )

            if include_finetuned and ckpt_p and ckpt_p.exists() and ckpt_p.suffix.lower() in cls._ALLOWED_CKPT_EXTS:
                ckpt_arc = f"finetuned/{ckpt_p.name}"
                zf.write(str(ckpt_p), arcname=ckpt_arc)
                has_ft = True
                if vocab_p and vocab_p.exists() and vocab_p.suffix.lower() in cls._ALLOWED_VOCAB_EXTS:
                    vocab_arc = f"finetuned/{vocab_p.name}"
                    zf.write(str(vocab_p), arcname=vocab_arc)

            manifest = {
                "format_version": PROFILE_FORMAT_VERSION,
                "name": profile["name"],
                "description": profile.get("description", ""),
                "ref_text": profile["ref_text"],
                "default_emotion": profile.get("default_emotion", DEFAULT_EMOTION_CATEGORIES[0]),
                "avatar_color": profile.get("avatar_color", "#6366f1"),
                "has_finetuned": has_ft,
                "finetuned_ckpt_arc": ckpt_arc,
                "finetuned_vocab_arc": vocab_arc,
                "emotion_buckets": manifest_buckets,
                "lexicon_rules": lexicon_rules,
                "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            zf.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))

        return output_archive_path

    @classmethod
    def import_profile(
        cls,
        db: DatabaseManager,
        archive_path: Path,
        custom_name: Optional[str] = None,
    ) -> Tuple[int, str]:
        archive_path = Path(archive_path)
        if not archive_path.exists():
            raise FileNotFoundError(f"Файл архива не найден: {archive_path}")

        extract_tmp = TEMP_DIR / f"import_vprofile_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
        extract_tmp.mkdir(parents=True, exist_ok=True)
        dest_dir: Optional[Path] = None
        created_profile_id: Optional[int] = None

        try:
            with zipfile.ZipFile(str(archive_path), "r") as zf:
                cls._validate_zip_safety(zf)
                zf.extractall(str(extract_tmp))

            manifest_file = cls._safe_resolve_inside(
                extract_tmp, "manifest.json", (".json",), 5 * 1024 * 1024
            )
            if not manifest_file:
                raise ValueError(
                    "Архив не содержит корректного manifest.json и не является файлом .vprofile."
                )

            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("Некорректный формат manifest.json в архиве .vprofile.")
            src_ref = cls._safe_resolve_inside(
                extract_tmp, "reference.wav", cls._ALLOWED_AUDIO_EXTS, cls._MAX_AUDIO_FILE_BYTES
            )
            if not src_ref or src_ref.stat().st_size < 256:
                raise ValueError("В архиве .vprofile отсутствует или повреждён эталонный файл reference.wav.")
            base_name = (custom_name or manifest.get("name") or archive_path.stem).strip()
            final_name = base_name
            counter = 2
            while db.get_profile_by_name(final_name) is not None:
                final_name = f"{base_name} ({counter})"
                counter += 1

            dest_dir = cls._allocate_unique_profile_dir(final_name)

            dest_ref = dest_dir / "reference.wav"
            shutil.copy2(src_ref, dest_ref)

            src_full = cls._safe_resolve_inside(
                extract_tmp, "full_recording.wav", cls._ALLOWED_AUDIO_EXTS, cls._MAX_AUDIO_FILE_BYTES
            )
            if src_full:
                shutil.copy2(src_full, dest_dir / "full_recording.wav")

            src_refs_dir = extract_tmp / "refs"
            if src_refs_dir.exists() and src_refs_dir.is_dir():
                dest_refs_dir = dest_dir / "refs"
                dest_refs_dir.mkdir(parents=True, exist_ok=True)
                for f in sorted(src_refs_dir.iterdir()):
                    safe_f = cls._safe_resolve_inside(
                        extract_tmp,
                        f"refs/{f.name}",
                        cls._ALLOWED_AUDIO_EXTS + (".txt",),
                        cls._MAX_AUDIO_FILE_BYTES,
                    )
                    if safe_f:
                        safe_target_name = f"{cls._safe_filename(safe_f.stem)}{safe_f.suffix.lower()}"
                        shutil.copy2(safe_f, dest_refs_dir / safe_target_name)

            ckpt_dest_str = ""
            vocab_dest_str = ""
            if manifest.get("has_finetuned") and manifest.get("finetuned_ckpt_arc"):
                src_ckpt = cls._safe_resolve_inside(
                    extract_tmp,
                    str(manifest["finetuned_ckpt_arc"]),
                    cls._ALLOWED_CKPT_EXTS,
                    cls._MAX_CKPT_FILE_BYTES,
                )
                if src_ckpt:
                    ft_dir = dest_dir / "checkpoints"
                    ft_dir.mkdir(parents=True, exist_ok=True)
                    dest_ckpt = ft_dir / src_ckpt.name
                    shutil.copy2(src_ckpt, dest_ckpt)
                    ckpt_dest_str = str(dest_ckpt)

                if manifest.get("finetuned_vocab_arc"):
                    src_vocab = cls._safe_resolve_inside(
                        extract_tmp,
                        str(manifest["finetuned_vocab_arc"]),
                        cls._ALLOWED_VOCAB_EXTS,
                        cls._MAX_VOCAB_FILE_BYTES,
                    )
                    if src_vocab:
                        ft_dir = dest_dir / "checkpoints"
                        ft_dir.mkdir(parents=True, exist_ok=True)
                        dest_vocab = ft_dir / src_vocab.name
                        shutil.copy2(src_vocab, dest_vocab)
                        vocab_dest_str = str(dest_vocab)

            created_profile_id = db.add_profile(
                name=final_name,
                ref_audio_path=str(dest_ref),
                ref_text=str(manifest.get("ref_text") or "Образец голоса."),
                description=str(manifest.get("description") or ""),
                finetuned_ckpt_path=ckpt_dest_str,
                finetuned_vocab_path=vocab_dest_str,
                default_emotion=str(manifest.get("default_emotion") or DEFAULT_EMOTION_CATEGORIES[0]),
                avatar_color=str(manifest.get("avatar_color") or "#6366f1"),
            )

            emo_dir = dest_dir / "emotions"
            emo_dir.mkdir(parents=True, exist_ok=True)
            for b_info in manifest.get("emotion_buckets", []):
                if not isinstance(b_info, dict):
                    continue
                arc_wav = str(b_info.get("arc_wav") or "")
                src_b_wav = cls._safe_resolve_inside(
                    extract_tmp, arc_wav, cls._ALLOWED_AUDIO_EXTS, cls._MAX_AUDIO_FILE_BYTES
                )
                if src_b_wav:
                    dst_b_wav = emo_dir / src_b_wav.name
                    shutil.copy2(src_b_wav, dst_b_wav)
                    db.set_emotion_bucket(
                        profile_id=created_profile_id,
                        category_name=str(b_info.get("category_name") or DEFAULT_EMOTION_CATEGORIES[0]),
                        ref_audio_path=str(dst_b_wav),
                        ref_text=str(b_info.get("ref_text") or manifest.get("ref_text") or ""),
                        duration_sec=float(b_info.get("duration_sec") or 0.0),
                        make_default=bool(b_info.get("is_default", False)),
                    )

            existing_patterns = {r["word_pattern"].lower() for r in db.get_pronunciation_rules()}
            for rule in manifest.get("lexicon_rules", []):
                if not isinstance(rule, dict):
                    continue
                pat = str(rule.get("word_pattern") or "").strip()
                repl = str(rule.get("replacement_text") or "").strip()
                if pat and repl and len(pat) <= 256 and pat.lower() not in existing_patterns:
                    db.add_pronunciation_rule(
                        word_pattern=pat,
                        replacement_text=repl,
                        case_sensitive=bool(rule.get("case_sensitive", False)),
                        is_regex=bool(rule.get("is_regex", False)),
                        category=str(rule.get("category") or final_name),
                    )
                    existing_patterns.add(pat.lower())

            return created_profile_id, final_name
        except Exception:
            if created_profile_id is not None:
                try:
                    db.delete_profile(created_profile_id, delete_files=False)
                except Exception:
                    pass
            if dest_dir is not None and dest_dir.exists():
                shutil.rmtree(dest_dir, ignore_errors=True)
            raise
        finally:
            shutil.rmtree(extract_tmp, ignore_errors=True)