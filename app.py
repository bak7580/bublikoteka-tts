import asyncio
import gc
import io
import os
import re
import subprocess
import threading
import wave
from pathlib import Path

import edge_tts
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import Response
from num2words import num2words
from piper import PiperVoice
from pydantic import BaseModel, Field

VOICES_DIR = Path(os.environ.get("VOICES_DIR", "/app/voices"))
MAX_TEXT_LEN = 80000
EDGE_CHUNK_LEN = 2800
PIPER_FALLBACK_MAX = 1200
SPEAKERS = {"dmitri", "irina"}
VOICE_ALIAS = {
    "aidar": "dmitri",
    "eugene": "dmitri",
    "ru-RU-DmitryNeural": "dmitri",
    "xenia": "irina",
    "baya": "irina",
    "kseniya": "irina",
    "ru-RU-SvetlanaNeural": "irina",
}
EDGE_VOICES = {
    "dmitri": "ru-RU-DmitryNeural",
    "irina": "ru-RU-SvetlanaNeural",
}

API_SECRET = os.environ.get("TTS_API_SECRET", "").strip()

app = FastAPI(title="Bublikoteka TTS", version="1.1.0")

_lock = threading.Lock()
_loaded_name: str | None = None
_loaded_voice: PiperVoice | None = None


def get_piper_voice(name: str) -> PiperVoice:
    global _loaded_name, _loaded_voice
    if _loaded_name == name and _loaded_voice is not None:
        return _loaded_voice
    onnx_path = VOICES_DIR / f"{name}.onnx"
    if not onnx_path.exists():
        raise HTTPException(status_code=500, detail=f"Voice model not found: {name}")
    _loaded_voice = None
    _loaded_name = None
    gc.collect()
    _loaded_voice = PiperVoice.load(str(onnx_path))
    _loaded_name = name
    return _loaded_voice


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LEN)
    speaker: str = Field(default="dmitri")


LATIN_WORDS = {
    "mcdonalds": "макдональдс",
    "kfc": "кэй эф си",
    "discord": "дискорд",
    "telegram": "телеграм",
    "capcut": "капкат",
    "standoff": "стандофф",
    "admonitor": "эдмонитор",
    "youtube": "ютуб",
    "tiktok": "тикток",
    "vk": "вэ ка",
    "pro": "про",
    "artem": "артём",
}

LATIN_TRANSLIT = {
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г",
    "h": "х", "i": "и", "j": "дж", "k": "к", "l": "л", "m": "м", "n": "н",
    "o": "о", "p": "п", "q": "к", "r": "р", "s": "с", "t": "т", "u": "у",
    "v": "в", "w": "в", "x": "кс", "y": "й", "z": "з",
}


def replace_numbers(m: re.Match) -> str:
    val = m.group(0)
    try:
        n = int(val)
        if n <= 999999999:
            return num2words(n, lang="ru")
    except Exception:
        pass
    return " ".join(num2words(int(d), lang="ru") for d in val)


def replace_latin(m: re.Match) -> str:
    word = m.group(0).lower()
    if word in LATIN_WORDS:
        return LATIN_WORDS[word]
    return "".join(LATIN_TRANSLIT.get(ch, "") for ch in word)


def prepare_for_edge(raw: str) -> str:
    t = raw.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"\bЖИРТРЕСТ\b", "Жиртрест", t)
    t = re.sub(r"\bЖТ\b", "Жэ Тэ", t)
    t = re.sub(r"\bАУ\b", "А У", t)
    t = re.sub(r"\bООС\b", "О О С", t)
    t = re.sub(r"\bПОВ\b", "П О В", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def prepare_for_piper(raw: str) -> str:
    t = prepare_for_edge(raw)
    t = t.replace("—", ", ").replace("–", ", ").replace("…", "...")
    t = re.sub(r"[«»\"“”„]", "", t)
    t = re.sub(r"\b\d+\b", replace_numbers, t)
    t = re.sub(r"[A-Za-z]+", replace_latin, t)
    t = re.sub(r"[^А-Яа-яЁё0-9\s.,!?;:\-\n]", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def split_chunks(text: str, limit: int = EDGE_CHUNK_LEN) -> list[str]:
    chunks: list[str] = []
    rest = text.strip()
    while len(rest) > limit:
        cut = max(
            rest.rfind("\n\n", 0, limit),
            rest.rfind(". ", 0, limit),
            rest.rfind("! ", 0, limit),
            rest.rfind("? ", 0, limit),
            rest.rfind(" ", 0, limit),
        )
        if cut <= limit * 0.3:
            cut = limit
        else:
            cut += 1
        part = rest[:cut].strip()
        if part:
            chunks.append(part)
        rest = rest[cut:].strip()
    if rest:
        chunks.append(rest)
    return chunks


async def synthesize_edge_mp3(text: str, speaker: str) -> bytes:
    voice_name = EDGE_VOICES[speaker]
    chunks = split_chunks(text, EDGE_CHUNK_LEN)
    parts: list[bytes] = []
    for chunk in chunks:
        comm = edge_tts.Communicate(chunk, voice_name)
        buf = bytearray()
        async def _collect():
            async for item in comm.stream():
                if item.get("type") == "audio" and item.get("data"):
                    buf.extend(item["data"])
        await asyncio.wait_for(_collect(), timeout=25)
        if not buf:
            raise RuntimeError("Empty audio chunk from edge-tts")
        parts.append(bytes(buf))
    return b"".join(parts)


def wav_to_mp3(wav_bytes: bytes) -> bytes:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-f", "wav",
            "-i", "pipe:0",
            "-c:a", "libmp3lame",
            "-b:a", "64k",
            "-f", "mp3",
            "pipe:1",
        ],
        input=wav_bytes,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def synthesize_piper_mp3(text: str, speaker: str) -> bytes:
    prepared = prepare_for_piper(text)
    if not prepared or not re.search(r"[А-Яа-яЁё]", prepared):
        raise ValueError("No speakable text")
    with _lock:
        voice = get_piper_voice(speaker)
        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wav_file:
            if hasattr(voice, "synthesize_wav"):
                voice.synthesize_wav(prepared, wav_file)
            else:
                voice.synthesize(prepared, wav_file)
        return wav_to_mp3(wav_buf.getvalue())


@app.get("/")
def health():
    available = [s for s in sorted(SPEAKERS) if (VOICES_DIR / f"{s}.onnx").exists()]
    return {"status": "ok", "engines": ["edge-tts", "piper"], "voices": available, "loaded_piper": _loaded_name}


@app.post("/tts")
async def tts(payload: TTSRequest, authorization: str | None = Header(default=None)):
    if API_SECRET and authorization != f"Bearer {API_SECRET}":
        raise HTTPException(status_code=401, detail="Unauthorized")

    speaker = VOICE_ALIAS.get(payload.speaker, payload.speaker)
    if speaker not in SPEAKERS:
        speaker = "dmitri"

    edge_text = prepare_for_edge(payload.text)
    if not edge_text:
        raise HTTPException(status_code=400, detail="No speakable text")

    try:
        mp3_bytes = await synthesize_edge_mp3(edge_text, speaker)
        return Response(content=mp3_bytes, media_type="audio/mpeg")
    except Exception as edge_err:
        print(f"edge-tts failed ({edge_err}), length={len(edge_text)}")
        if len(edge_text) <= PIPER_FALLBACK_MAX:
            try:
                mp3_bytes = await asyncio.to_thread(synthesize_piper_mp3, payload.text, speaker)
                return Response(content=mp3_bytes, media_type="audio/mpeg")
            except Exception as piper_err:
                raise HTTPException(status_code=502, detail=f"edge-tts: {edge_err}; piper: {piper_err}")
        raise HTTPException(status_code=502, detail=f"edge-tts failed: {edge_err}")
