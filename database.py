import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import DB_PATH, DEFAULT_EMOTION_CATEGORIES, PROFILES_DIR


class DatabaseManager:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self._init_db()
        self._migrate_schema()
        self._seed_defaults()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=20.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @staticmethod
    def _now() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _init_db(self) -> None:
        with self._get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS voice_profiles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    description TEXT DEFAULT '',
                    ref_audio_path TEXT NOT NULL,
                    ref_text TEXT NOT NULL,
                    finetuned_ckpt_path TEXT DEFAULT '',
                    finetuned_vocab_path TEXT DEFAULT '',
                    dataset_dir TEXT DEFAULT '',
                    default_emotion TEXT DEFAULT 'По умолчанию (Neutral)',
                    avatar_color TEXT DEFAULT '#6366f1',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS profile_emotion_buckets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_id INTEGER NOT NULL,
                    category_name TEXT NOT NULL,
                    ref_audio_path TEXT NOT NULL,
                    ref_text TEXT NOT NULL,
                    duration_sec REAL DEFAULT 0.0,
                    is_default INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    UNIQUE(profile_id, category_name),
                    FOREIGN KEY(profile_id) REFERENCES voice_profiles(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pronunciation_rules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    word_pattern TEXT NOT NULL,
                    replacement_text TEXT NOT NULL,
                    case_sensitive INTEGER DEFAULT 0,
                    is_regex INTEGER DEFAULT 0,
                    category TEXT DEFAULT 'Общий',
                    enabled INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS generation_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    progress_pct INTEGER DEFAULT 0,
                    status_message TEXT DEFAULT '',
                    error_log TEXT DEFAULT '',
                    payload_json TEXT NOT NULL,
                    output_path TEXT DEFAULT '',
                    takes_json TEXT DEFAULT '[]',
                    selected_take INTEGER DEFAULT 0,
                    duration_sec REAL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    finished_at TEXT DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS generation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_id INTEGER,
                    profile_name TEXT,
                    engine_name TEXT,
                    text_length INTEGER,
                    duration_sec REAL,
                    output_path TEXT NOT NULL,
                    takes_json TEXT DEFAULT '[]',
                    selected_take INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(profile_id) REFERENCES voice_profiles(id) ON DELETE SET NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS mod_projects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    game_title TEXT DEFAULT '',
                    orig_audio_dir TEXT DEFAULT '',
                    output_dir TEXT DEFAULT '',
                    mix_mode TEXT DEFAULT 'dubbing',
                    ducking_db REAL DEFAULT -14.0,
                    eq_matching INTEGER DEFAULT 0,
                    vocal_isolation INTEGER DEFAULT 0,
                    export_sr INTEGER DEFAULT 24000,
                    export_format TEXT DEFAULT 'wav',
                    export_channels INTEGER DEFAULT 1,
                    takes_count INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS mod_lines (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id INTEGER NOT NULL,
                    line_id TEXT NOT NULL,
                    relative_audio_path TEXT DEFAULT '',
                    orig_audio_path TEXT DEFAULT '',
                    character_name TEXT DEFAULT '',
                    orig_text TEXT DEFAULT '',
                    ru_text TEXT NOT NULL,
                    clone_mode TEXT DEFAULT 'auto_1to1',
                    assigned_profile_id INTEGER DEFAULT NULL,
                    emotion_category TEXT DEFAULT 'По умолчанию (Neutral)',
                    status TEXT DEFAULT 'pending',
                    output_path TEXT DEFAULT '',
                    takes_json TEXT DEFAULT '[]',
                    selected_take INTEGER DEFAULT 0,
                    duration_sec REAL DEFAULT 0.0,
                    synth_hash TEXT DEFAULT '',
                    FOREIGN KEY(project_id) REFERENCES mod_projects(id) ON DELETE CASCADE,
                    FOREIGN KEY(assigned_profile_id) REFERENCES voice_profiles(id) ON DELETE SET NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _migrate_schema(self) -> None:
        with self._get_conn() as conn:
            prof_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(voice_profiles)").fetchall()
            }
            if "description" not in prof_cols:
                conn.execute(
                    "ALTER TABLE voice_profiles ADD COLUMN description TEXT DEFAULT ''"
                )
            if "default_emotion" not in prof_cols:
                conn.execute(
                    "ALTER TABLE voice_profiles ADD COLUMN default_emotion TEXT DEFAULT 'По умолчанию (Neutral)'"
                )
            if "avatar_color" not in prof_cols:
                conn.execute(
                    "ALTER TABLE voice_profiles ADD COLUMN avatar_color TEXT DEFAULT '#6366f1'"
                )

            hist_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(generation_history)").fetchall()
            }
            if "takes_json" not in hist_cols:
                conn.execute(
                    "ALTER TABLE generation_history ADD COLUMN takes_json TEXT DEFAULT '[]'"
                )
            if "selected_take" not in hist_cols:
                conn.execute(
                    "ALTER TABLE generation_history ADD COLUMN selected_take INTEGER DEFAULT 0"
                )

            queue_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(generation_queue)").fetchall()
            }
            if "error_log" not in queue_cols:
                conn.execute(
                    "ALTER TABLE generation_queue ADD COLUMN error_log TEXT DEFAULT ''"
                )

            mod_lines_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(mod_lines)").fetchall()
            }
            if "synth_hash" not in mod_lines_cols:
                conn.execute(
                    "ALTER TABLE mod_lines ADD COLUMN synth_hash TEXT DEFAULT ''"
                )

            profiles = conn.execute("SELECT * FROM voice_profiles").fetchall()
            for p in profiles:
                buckets = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM profile_emotion_buckets WHERE profile_id = ?",
                    (p["id"],),
                ).fetchone()
                if buckets and buckets["cnt"] == 0:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO profile_emotion_buckets
                        (profile_id, category_name, ref_audio_path, ref_text, duration_sec, is_default, created_at)
                        VALUES (?, ?, ?, ?, 0.0, 1, ?)
                        """,
                        (
                            p["id"],
                            DEFAULT_EMOTION_CATEGORIES[0],
                            p["ref_audio_path"],
                            p["ref_text"],
                            self._now(),
                        ),
                    )
            conn.commit()

    def _seed_defaults(self) -> None:
        with self._get_conn() as conn:
            cnt = conn.execute("SELECT COUNT(*) AS c FROM pronunciation_rules").fetchone()["c"]
            if cnt == 0:
                starter_rules = [
                    ("DLC", "ди эл с+и", 0, 0, "Игровые термины"),
                    ("NPC", "эн пи с+и", 0, 0, "Игровые термины"),
                    ("RPG", "эр пэ г+э", 0, 0, "Игровые термины"),
                    ("Arasaka", "Арас+ака", 0, 0, "Cyberpunk 2077"),
                    ("Night City", "Найт-С+ити", 0, 0, "Cyberpunk 2077"),
                ]
                for pat, repl, cs, rx, cat in starter_rules:
                    conn.execute(
                        """
                        INSERT INTO pronunciation_rules
                        (word_pattern, replacement_text, case_sensitive, is_regex, category, enabled, created_at)
                        VALUES (?, ?, ?, ?, ?, 1, ?)
                        """,
                        (pat, repl, cs, rx, cat, self._now()),
                    )
            conn.commit()

    @staticmethod
    def resolve_emotion_ref_from_profile(profile: Dict, emotion_name: str) -> Tuple[Path, str]:
        buckets = profile.get("emotion_buckets") or []
        emo_clean = (emotion_name or "").strip().lower()
        if emo_clean:
            for b in buckets:
                cat = str(b.get("category_name", "")).strip().lower()
                if cat == emo_clean or emo_clean in cat or cat in emo_clean:
                    p = Path(b.get("ref_audio_path", ""))
                    if p.exists():
                        return p, str(b.get("ref_text") or profile.get("ref_text", ""))

        for b in buckets:
            if b.get("is_default"):
                p = Path(b.get("ref_audio_path", ""))
                if p.exists():
                    return p, str(b.get("ref_text") or profile.get("ref_text", ""))

        for b in buckets:
            p = Path(b.get("ref_audio_path", ""))
            if p.exists():
                return p, str(b.get("ref_text") or profile.get("ref_text", ""))

        return Path(profile.get("ref_audio_path", "")), str(profile.get("ref_text", ""))

    def recover_stuck_jobs(self) -> int:
        with self._get_conn() as conn:
            cursor = conn.execute(
                """
                UPDATE generation_queue
                SET status = 'cancelled',
                    status_message = 'Прервано при перезапуске приложения',
                    finished_at = ?
                WHERE status = 'running'
                """,
                (self._now(),),
            )
            conn.commit()
            return int(cursor.rowcount or 0)

    def get_setting(self, key: str, default: str = "") -> str:
        with self._get_conn() as conn:
            row = conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self._get_conn() as conn:
            conn.execute(
                "INSERT INTO app_settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )
            conn.commit()

    def add_profile(
        self,
        name: str,
        ref_audio_path: str,
        ref_text: str,
        description: str = "",
        finetuned_ckpt_path: str = "",
        finetuned_vocab_path: str = "",
        dataset_dir: str = "",
        default_emotion: str = DEFAULT_EMOTION_CATEGORIES[0],
        avatar_color: str = "#6366f1",
    ) -> int:
        now = self._now()
        with self._get_conn() as conn:
            cursor = conn.execute(
                """
                INSERT INTO voice_profiles
                (name, description, ref_audio_path, ref_text, finetuned_ckpt_path, finetuned_vocab_path,
                 dataset_dir, default_emotion, avatar_color, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name.strip(),
                    description.strip(),
                    str(ref_audio_path),
                    ref_text.strip(),
                    str(finetuned_ckpt_path),
                    str(finetuned_vocab_path),
                    str(dataset_dir),
                    default_emotion,
                    avatar_color,
                    now,
                ),
            )
            profile_id = int(cursor.lastrowid)
            conn.execute(
                """
                INSERT OR REPLACE INTO profile_emotion_buckets
                (profile_id, category_name, ref_audio_path, ref_text, duration_sec, is_default, created_at)
                VALUES (?, ?, ?, ?, 0.0, 1, ?)
                """,
                (profile_id, default_emotion, str(ref_audio_path), ref_text.strip(), now),
            )
            conn.commit()
            return profile_id

    def update_profile_finetune(
        self,
        profile_id: int,
        ckpt_path: str,
        vocab_path: str,
        dataset_dir: str = "",
    ) -> None:
        with self._get_conn() as conn:
            conn.execute(
                """
                UPDATE voice_profiles
                SET finetuned_ckpt_path = ?, finetuned_vocab_path = ?, dataset_dir = ?
                WHERE id = ?
                """,
                (str(ckpt_path), str(vocab_path), str(dataset_dir), profile_id),
            )
            conn.commit()

    def update_profile_dataset_dir(self, profile_id: int, dataset_dir: str) -> None:
        with self._get_conn() as conn:
            conn.execute(
                "UPDATE voice_profiles SET dataset_dir = ? WHERE id = ?",
                (str(dataset_dir), profile_id),
            )
            conn.commit()

    def update_profile_description(self, profile_id: int, description: str) -> None:
        with self._get_conn() as conn:
            conn.execute(
                "UPDATE voice_profiles SET description = ? WHERE id = ?",
                (description.strip(), profile_id),
            )
            conn.commit()

    def update_profile_ref(
        self,
        profile_id: int,
        ref_audio_path: str,
        ref_text: str,
        description: Optional[str] = None,
    ) -> None:
        with self._get_conn() as conn:
            if description is not None:
                conn.execute(
                    "UPDATE voice_profiles SET ref_audio_path = ?, ref_text = ?, description = ? WHERE id = ?",
                    (str(ref_audio_path), ref_text.strip(), description.strip(), profile_id),
                )
            else:
                conn.execute(
                    "UPDATE voice_profiles SET ref_audio_path = ?, ref_text = ? WHERE id = ?",
                    (str(ref_audio_path), ref_text.strip(), profile_id),
                )
            conn.execute(
                """
                INSERT INTO profile_emotion_buckets
                (profile_id, category_name, ref_audio_path, ref_text, duration_sec, is_default, created_at)
                VALUES (?, ?, ?, ?, 0.0, 1, ?)
                ON CONFLICT(profile_id, category_name) DO UPDATE SET
                    ref_audio_path = excluded.ref_audio_path,
                    ref_text = excluded.ref_text
                """,
                (
                    profile_id,
                    DEFAULT_EMOTION_CATEGORIES[0],
                    str(ref_audio_path),
                    ref_text.strip(),
                    self._now(),
                ),
            )
            conn.commit()

    def set_emotion_bucket(
        self,
        profile_id: int,
        category_name: str,
        ref_audio_path: str,
        ref_text: str,
        duration_sec: float = 0.0,
        make_default: bool = False,
    ) -> int:
        now = self._now()
        cat_clean = category_name.strip() or DEFAULT_EMOTION_CATEGORIES[0]
        with self._get_conn() as conn:
            if make_default:
                conn.execute(
                    "UPDATE profile_emotion_buckets SET is_default = 0 WHERE profile_id = ?",
                    (profile_id,),
                )
                conn.execute(
                    "UPDATE voice_profiles SET ref_audio_path = ?, ref_text = ?, default_emotion = ? WHERE id = ?",
                    (str(ref_audio_path), ref_text.strip(), cat_clean, profile_id),
                )

            cursor = conn.execute(
                """
                INSERT INTO profile_emotion_buckets
                (profile_id, category_name, ref_audio_path, ref_text, duration_sec, is_default, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(profile_id, category_name) DO UPDATE SET
                    ref_audio_path = excluded.ref_audio_path,
                    ref_text = excluded.ref_text,
                    duration_sec = excluded.duration_sec,
                    is_default = CASE WHEN excluded.is_default = 1 THEN 1 ELSE profile_emotion_buckets.is_default END
                """,
                (
                    profile_id,
                    cat_clean,
                    str(ref_audio_path),
                    ref_text.strip(),
                    float(duration_sec),
                    1 if make_default else 0,
                    now,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid or 0)

    def get_emotion_buckets(self, profile_id: int) -> List[Dict]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM profile_emotion_buckets WHERE profile_id = ? ORDER BY is_default DESC, id ASC",
                (profile_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_emotion_bucket(self, profile_id: int, category_name: str) -> Optional[Dict]:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM profile_emotion_buckets WHERE profile_id = ? AND LOWER(category_name) LIKE LOWER(?)",
                (profile_id, f"%{category_name.strip()}%"),
            ).fetchone()
            if row:
                return dict(row)
            fallback = conn.execute(
                "SELECT * FROM profile_emotion_buckets WHERE profile_id = ? ORDER BY is_default DESC, id ASC LIMIT 1",
                (profile_id,),
            ).fetchone()
            return dict(fallback) if fallback else None

    def delete_emotion_bucket(self, bucket_id: int) -> None:
        with self._get_conn() as conn:
            conn.execute("DELETE FROM profile_emotion_buckets WHERE id = ? AND is_default = 0", (bucket_id,))
            conn.commit()

    def get_profiles(self) -> List[Dict]:
        with self._get_conn() as conn:
            rows = conn.execute("SELECT * FROM voice_profiles ORDER BY id DESC").fetchall()
            result: List[Dict] = []
            for r in rows:
                d = dict(r)
                buckets = conn.execute(
                    "SELECT * FROM profile_emotion_buckets WHERE profile_id = ? ORDER BY is_default DESC, id ASC",
                    (d["id"],),
                ).fetchall()
                d["emotion_buckets"] = [dict(b) for b in buckets]
                result.append(d)
            return result

    def get_profile_by_id(self, profile_id: int) -> Optional[Dict]:
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM voice_profiles WHERE id = ?", (profile_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            buckets = conn.execute(
                "SELECT * FROM profile_emotion_buckets WHERE profile_id = ? ORDER BY is_default DESC, id ASC",
                (d["id"],),
            ).fetchall()
            d["emotion_buckets"] = [dict(b) for b in buckets]
            return d

    def get_profile_by_name(self, name: str) -> Optional[Dict]:
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM voice_profiles WHERE name = ?", (name.strip(),)).fetchone()
            if not row:
                return None
            return self.get_profile_by_id(int(row["id"]))

    def delete_profile(self, profile_id: int, delete_files: bool = False) -> None:
        profile = self.get_profile_by_id(profile_id) if delete_files else None
        with self._get_conn() as conn:
            conn.execute("DELETE FROM profile_emotion_buckets WHERE profile_id = ?", (profile_id,))
            conn.execute("DELETE FROM voice_profiles WHERE id = ?", (profile_id,))
            conn.commit()
        if delete_files and profile:
            try:
                ref_p = Path(profile.get("ref_audio_path", ""))
                if ref_p.parent.exists() and ref_p.parent.parent == PROFILES_DIR:
                    shutil.rmtree(ref_p.parent, ignore_errors=True)
            except Exception:
                pass

    def get_pronunciation_rules(self, only_enabled: bool = False, category: Optional[str] = None) -> List[Dict]:
        query = "SELECT * FROM pronunciation_rules WHERE 1=1"
        params: List[Any] = []
        if only_enabled:
            query += " AND enabled = 1"
        if category and category != "Все":
            query += " AND category = ?"
            params.append(category)
        query += " ORDER BY LENGTH(word_pattern) DESC, id DESC"
        with self._get_conn() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def add_pronunciation_rule(
        self,
        word_pattern: str,
        replacement_text: str,
        case_sensitive: bool = False,
        is_regex: bool = False,
        category: str = "Общий",
        enabled: bool = True,
    ) -> int:
        with self._get_conn() as conn:
            cursor = conn.execute(
                """
                INSERT INTO pronunciation_rules
                (word_pattern, replacement_text, case_sensitive, is_regex, category, enabled, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    word_pattern.strip(),
                    replacement_text.strip(),
                    1 if case_sensitive else 0,
                    1 if is_regex else 0,
                    category.strip() or "Общий",
                    1 if enabled else 0,
                    self._now(),
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def update_pronunciation_rule(
        self,
        rule_id: int,
        word_pattern: str,
        replacement_text: str,
        case_sensitive: bool,
        is_regex: bool,
        category: str,
        enabled: bool,
    ) -> None:
        with self._get_conn() as conn:
            conn.execute(
                """
                UPDATE pronunciation_rules
                SET word_pattern = ?, replacement_text = ?, case_sensitive = ?,
                    is_regex = ?, category = ?, enabled = ?
                WHERE id = ?
                """,
                (
                    word_pattern.strip(),
                    replacement_text.strip(),
                    1 if case_sensitive else 0,
                    1 if is_regex else 0,
                    category.strip() or "Общий",
                    1 if enabled else 0,
                    rule_id,
                ),
            )
            conn.commit()

    def delete_pronunciation_rule(self, rule_id: int) -> None:
        with self._get_conn() as conn:
            conn.execute("DELETE FROM pronunciation_rules WHERE id = ?", (rule_id,))
            conn.commit()

    def enqueue_job(self, job_type: str, title: str, payload: Dict[str, Any]) -> int:
        with self._get_conn() as conn:
            cursor = conn.execute(
                """
                INSERT INTO generation_queue
                (job_type, title, status, progress_pct, status_message, error_log, payload_json, created_at)
                VALUES (?, ?, 'pending', 0, 'Ожидание в очереди...', '', ?, ?)
                """,
                (job_type, title, json.dumps(payload, ensure_ascii=False), self._now()),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def get_next_pending_job(self) -> Optional[Dict]:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM generation_queue WHERE status = 'pending' ORDER BY id ASC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            try:
                d["payload"] = json.loads(d.get("payload_json") or "{}")
            except Exception:
                d["payload"] = {}
            return d

    def update_job_progress(self, job_id: int, status: str, progress_pct: int, message: str) -> None:
        with self._get_conn() as conn:
            conn.execute(
                """
                UPDATE generation_queue
                SET status = ?, progress_pct = ?, status_message = ?
                WHERE id = ?
                """,
                (status, int(progress_pct), message, job_id),
            )
            conn.commit()

    def complete_job(
        self,
        job_id: int,
        output_path: str,
        duration_sec: float,
        takes_paths: Optional[List[str]] = None,
        status: str = "completed",
        message: str = "Готово",
        error_log: str = "",
    ) -> None:
        takes_str = json.dumps(takes_paths or ([output_path] if output_path else []), ensure_ascii=False)
        with self._get_conn() as conn:
            conn.execute(
                """
                UPDATE generation_queue
                SET status = ?, progress_pct = CASE WHEN ? = 'completed' THEN 100 ELSE progress_pct END,
                    status_message = ?, error_log = ?,
                    output_path = ?, takes_json = ?, duration_sec = ?, finished_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    status,
                    message,
                    str(error_log or ""),
                    str(output_path),
                    takes_str,
                    float(duration_sec),
                    self._now(),
                    job_id,
                ),
            )
            conn.commit()

    def get_queue_jobs(self, limit: int = 50) -> List[Dict]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM generation_queue ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            result: List[Dict] = []
            for r in rows:
                d = dict(r)
                try:
                    d["takes"] = json.loads(d.get("takes_json") or "[]")
                except Exception:
                    d["takes"] = []
                result.append(d)
            return result

    def clear_finished_jobs(self) -> None:
        with self._get_conn() as conn:
            conn.execute("DELETE FROM generation_queue WHERE status IN ('completed', 'failed', 'cancelled')")
            conn.commit()

    def log_generation(
        self,
        profile_id: Optional[int],
        profile_name: str,
        engine_name: str,
        text_length: int,
        duration_sec: float,
        output_path: str,
        takes_paths: Optional[List[str]] = None,
    ) -> int:
        now = self._now()
        takes_list = takes_paths if takes_paths else [str(output_path)]
        with self._get_conn() as conn:
            cursor = conn.execute(
                """
                INSERT INTO generation_history
                (profile_id, profile_name, engine_name, text_length, duration_sec, output_path, takes_json, selected_take, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    profile_id,
                    profile_name,
                    engine_name,
                    text_length,
                    duration_sec,
                    str(output_path),
                    json.dumps(takes_list, ensure_ascii=False),
                    now,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def update_history_selected_take(self, history_id: int, selected_take: int, output_path: str) -> None:
        with self._get_conn() as conn:
            conn.execute(
                "UPDATE generation_history SET selected_take = ?, output_path = ? WHERE id = ?",
                (int(selected_take), str(output_path), history_id),
            )
            conn.commit()

    def get_generation_history(self, limit: int = 50) -> List[Dict]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM generation_history ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            result: List[Dict] = []
            for r in rows:
                d = dict(r)
                try:
                    d["takes"] = json.loads(d.get("takes_json") or "[]")
                except Exception:
                    d["takes"] = [d["output_path"]] if d.get("output_path") else []
                result.append(d)
            return result

    def clear_generation_history(self) -> None:
        with self._get_conn() as conn:
            conn.execute("DELETE FROM generation_history")
            conn.commit()

    def create_mod_project(
        self,
        name: str,
        game_title: str,
        orig_audio_dir: str,
        output_dir: str,
        mix_mode: str = "dubbing",
        ducking_db: float = -14.0,
        eq_matching: bool = False,
        vocal_isolation: bool = False,
        export_sr: int = 24000,
        export_format: str = "wav",
        export_channels: int = 1,
        takes_count: int = 1,
    ) -> int:
        with self._get_conn() as conn:
            cursor = conn.execute(
                """
                INSERT INTO mod_projects
                (name, game_title, orig_audio_dir, output_dir, mix_mode, ducking_db,
                 eq_matching, vocal_isolation, export_sr, export_format, export_channels, takes_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name.strip(),
                    game_title.strip(),
                    str(orig_audio_dir),
                    str(output_dir),
                    mix_mode,
                    float(ducking_db),
                    1 if eq_matching else 0,
                    1 if vocal_isolation else 0,
                    int(export_sr),
                    export_format,
                    int(export_channels),
                    int(takes_count),
                    self._now(),
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def update_mod_project_settings(
        self,
        project_id: int,
        mix_mode: str,
        ducking_db: float,
        eq_matching: bool,
        vocal_isolation: bool,
        export_sr: int,
        export_format: str,
        export_channels: int,
        takes_count: int,
    ) -> None:
        with self._get_conn() as conn:
            conn.execute(
                """
                UPDATE mod_projects
                SET mix_mode = ?, ducking_db = ?, eq_matching = ?, vocal_isolation = ?,
                    export_sr = ?, export_format = ?, export_channels = ?, takes_count = ?
                WHERE id = ?
                """,
                (
                    mix_mode,
                    float(ducking_db),
                    1 if eq_matching else 0,
                    1 if vocal_isolation else 0,
                    int(export_sr),
                    export_format,
                    int(export_channels),
                    int(takes_count),
                    project_id,
                ),
            )
            conn.commit()

    def get_mod_projects(self) -> List[Dict]:
        with self._get_conn() as conn:
            rows = conn.execute("SELECT * FROM mod_projects ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    def delete_mod_project(self, project_id: int) -> None:
        with self._get_conn() as conn:
            conn.execute("DELETE FROM mod_lines WHERE project_id = ?", (project_id,))
            conn.execute("DELETE FROM mod_projects WHERE id = ?", (project_id,))
            conn.commit()

    def bulk_insert_mod_lines(self, project_id: int, lines: List[Dict[str, Any]]) -> None:
        with self._get_conn() as conn:
            for ln in lines:
                conn.execute(
                    """
                    INSERT INTO mod_lines
                    (project_id, line_id, relative_audio_path, orig_audio_path, character_name,
                     orig_text, ru_text, clone_mode, assigned_profile_id, emotion_category, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
                    """,
                    (
                        project_id,
                        str(ln.get("line_id", "")),
                        str(ln.get("relative_audio_path", "")),
                        str(ln.get("orig_audio_path", "")),
                        str(ln.get("character_name", "")),
                        str(ln.get("orig_text", "")),
                        str(ln.get("ru_text", "")),
                        str(ln.get("clone_mode", "auto_1to1")),
                        ln.get("assigned_profile_id"),
                        str(ln.get("emotion_category", DEFAULT_EMOTION_CATEGORIES[0])),
                    ),
                )
            conn.commit()

    def get_mod_lines(self, project_id: int) -> List[Dict]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM mod_lines WHERE project_id = ? ORDER BY id ASC",
                (project_id,),
            ).fetchall()
            result: List[Dict] = []
            for r in rows:
                d = dict(r)
                try:
                    d["takes"] = json.loads(d.get("takes_json") or "[]")
                except Exception:
                    d["takes"] = []
                result.append(d)
            return result

    def update_mod_line(
        self,
        line_db_id: int,
        ru_text: Optional[str] = None,
        character_name: Optional[str] = None,
        clone_mode: Optional[str] = None,
        assigned_profile_id: Optional[int] = None,
        emotion_category: Optional[str] = None,
        orig_text: Optional[str] = None,
    ) -> None:
        fields: List[str] = []
        params: List[Any] = []
        if ru_text is not None:
            fields.append("ru_text = ?")
            params.append(ru_text.strip())
        if character_name is not None:
            fields.append("character_name = ?")
            params.append(character_name.strip())
        if clone_mode is not None:
            fields.append("clone_mode = ?")
            params.append(clone_mode)
        if assigned_profile_id is not None:
            fields.append("assigned_profile_id = ?")
            params.append(assigned_profile_id if assigned_profile_id > 0 else None)
        if emotion_category is not None:
            fields.append("emotion_category = ?")
            params.append(emotion_category)
        if orig_text is not None:
            fields.append("orig_text = ?")
            params.append(orig_text.strip())

        if not fields:
            return
        params.append(line_db_id)
        with self._get_conn() as conn:
            conn.execute(f"UPDATE mod_lines SET {', '.join(fields)} WHERE id = ?", params)
            conn.commit()

    def update_mod_line_result(
        self,
        line_db_id: int,
        status: str,
        output_path: str,
        duration_sec: float,
        takes_paths: Optional[List[str]] = None,
        selected_take: int = 0,
        synth_hash: str = "",
    ) -> None:
        takes_str = json.dumps(takes_paths or ([output_path] if output_path else []), ensure_ascii=False)
        with self._get_conn() as conn:
            conn.execute(
                """
                UPDATE mod_lines
                SET status = ?, output_path = ?, duration_sec = ?, takes_json = ?, selected_take = ?, synth_hash = ?
                WHERE id = ?
                """,
                (
                    status,
                    str(output_path),
                    float(duration_sec),
                    takes_str,
                    int(selected_take),
                    str(synth_hash or ""),
                    line_db_id,
                ),
            )
            conn.commit()