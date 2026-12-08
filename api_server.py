import threading
import uuid
from typing import Optional
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from config import APP_VERSION, OUTPUTS_DIR
from core.tts_engines import F5TTSRussianEngine, LongFormSynthesizer
from database import DatabaseManager


class OpenAISpeechRequest(BaseModel):
    model: str = F5TTSRussianEngine.name
    input: str
    voice: str = "default"
    speed: float = 1.0
    response_format: str = "wav"


def create_api_app(db: DatabaseManager, synthesizer: LongFormSynthesizer) -> FastAPI:
    app = FastAPI(title="VoiceClone Local API", version=str(APP_VERSION))
    lock = threading.Lock()

    @app.get("/v1/voices")
    def list_voices():
        profiles = db.get_profiles()
        return {
            "voices": [
                {
                    "id": p["id"],
                    "name": p["name"],
                    "has_finetuned_weights": bool(p.get("finetuned_ckpt_path")),
                    "emotions": [b["category_name"] for b in p.get("emotion_buckets", [])],
                }
                for p in profiles
            ]
        }

    @app.post("/v1/audio/speech")
    def generate_speech(req: OpenAISpeechRequest):
        profiles = db.get_profiles()
        if not profiles:
            raise HTTPException(
                status_code=404,
                detail="Сначала создайте хотя бы один голосовой профиль в приложении.",
            )

        profile = db.get_profile_by_name(req.voice)
        if profile is None:
            profile = profiles[0]

        out_file = OUTPUTS_DIR / f"api_{uuid.uuid4().hex[:8]}.wav"
        engine_name = (
            req.model
            if req.model in synthesizer.engines
            else F5TTSRussianEngine.name
        )
        lexicon_rules = db.get_pronunciation_rules(only_enabled=True)

        with lock:
            try:
                wav_path, dur, takes_paths = synthesizer.synthesize_long_text(
                    engine_name=engine_name,
                    profile=profile,
                    raw_text=req.input,
                    output_path=out_file,
                    speed=req.speed,
                    lexicon_rules=lexicon_rules,
                )
                db.log_generation(
                    profile_id=profile["id"],
                    profile_name=profile["name"],
                    engine_name=engine_name,
                    text_length=len(req.input),
                    duration_sec=dur,
                    output_path=str(wav_path),
                    takes_paths=[str(p) for p in takes_paths],
                )
                return FileResponse(str(wav_path), media_type="audio/wav", filename=wav_path.name)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc))

    return app


class BackgroundAPIServer:
    def __init__(
        self,
        db: DatabaseManager,
        synthesizer: LongFormSynthesizer,
        host: str = "127.0.0.1",
        port: int = 8010,
    ):
        self.host = host
        self.port = port
        self.app = create_api_app(db, synthesizer)
        self._server: Optional[uvicorn.Server] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running:
            return
        config = uvicorn.Config(self.app, host=self.host, port=self.port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None