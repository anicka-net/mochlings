"""Optional world-side Moon Pavilion NPC: Daughter (花兒) poetry sampler.

Clean pure-NumPy CPU implementation of the 2-layer, 2-head, 128-dim character
transformer with shifted-half-key attention and a copy/pointer head.

Architectural & legal boundaries:
- ZERO NEURAL LEAKAGE: Daughter is strictly an ambient world-side fixture in
  the Moon Pavilion. Nothing here ever enters a Mochling's Observation,
  reward, memory bank, or policy.
- NO REDISTRIBUTED WEIGHTS: The repository and AppImage never bundle OpenAI's
  weights. Players who want the original Daughter (花兒) weights can click the
  opt-in "Invite Daughter" button (like a Linux firmware downloader), which
  fetches the weights directly into ``~/.local/share/mochlings/daughter/`` and
  verifies their SHA-256 before running 100% locally offline thereafter.
- CPU-ONLY: Plain NumPy float32/float64 arithmetic, no PyTorch, no GPU.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import struct
import time
from pathlib import Path
from mochi.terrarium.daughter_gloss import gloss_chinese_poem
import re
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

import numpy as np

SAMPLER_URL = (
    "https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/"
    "ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html"
)
HF_BACKUP_CONFIG_URL = (
    "https://huggingface.co/Sauers/daughter-eim1/resolve/main/config.json"
)
HF_BACKUP_WEIGHTS_URL = (
    "https://huggingface.co/Sauers/daughter-eim1/resolve/main/model.safetensors"
)
EXPECTED_WEIGHTS_SHA256 = (
    "c5eec640fe2d67322d0d941c1519bc04d019a273829678097e3fc5f20a696142"
)

DEFAULT_PROMPTS: Tuple[str, ...] = (
    "~今夜的月",
    "~春風又來",
    "~花兒",
    "~你還記得嗎？",
    "~荷香",
    "~燈火",
)

LULLABY_PROMPTS: Tuple[str, ...] = (
    "~夢",
    "~夜",
    "~星",
    "~今夜的月",
)

# Crude, deterministic lexicon mood classifier over Daughter's 384-char vocab.
MOOD_WARM_JOY = "warm_joy"
MOOD_MOON_CALM = "moon_calm"
MOOD_LONGING_WIND = "longing_wind"

_MOOD_CHARS: Dict[str, str] = {
    MOOD_WARM_JOY: "花春笑愛歡喜美暖歌唱樂蝶桃香亮光螢幸甜",
    MOOD_MOON_CALM: "月夜夢星睡寂雲水舟荷燈清慢宵靜安玉",
    MOOD_LONGING_WIND: "風雨秋冬霜雪冷寒淚離忘遠碎空舊遲孤",
}

PAVILION_X = 39.2
PAVILION_RADIUS_M = 2.6
PAVILION_COOLDOWN_S = 14.0


def classify_poem_mood(poem: str) -> str:
    """Classify a Traditional Chinese poem line into one of 3 gentle moods."""
    if not poem:
        return MOOD_MOON_CALM
    scores = {
        MOOD_WARM_JOY: sum(1 for ch in poem if ch in _MOOD_CHARS[MOOD_WARM_JOY]),
        MOOD_MOON_CALM: sum(1 for ch in poem if ch in _MOOD_CHARS[MOOD_MOON_CALM]),
        MOOD_LONGING_WIND: sum(1 for ch in poem if ch in _MOOD_CHARS[MOOD_LONGING_WIND]),
    }
    best_mood = MOOD_MOON_CALM
    best_score = -1
    for mood in (MOOD_WARM_JOY, MOOD_LONGING_WIND, MOOD_MOON_CALM):
        if scores[mood] > best_score:
            best_score = scores[mood]
            best_mood = mood
    return best_mood if best_score > 0 else MOOD_MOON_CALM


def _seed_from_text(text: str, salt: int = 0) -> int:
    digest = hashlib.sha256(f"{salt}:{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def _extract_reply_prompt(poem: str, target_model: "DaughterModel") -> str:
    """Take the closing 2-4 valid vocabulary characters from a poem to seed a reply."""
    chars = [ch for ch in poem if ch in target_model.letters and ch not in ("~", "＊", "\n", "。", "，", "？", "！", " ")]
    if not chars:
        return "~花兒"
    tail = "".join(chars[-3:])
    return "~" + tail


def default_daughter_dir() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    return base / "mochlings" / "daughter"


def default_granddaughter_dirs() -> List[Path]:
    dirs: List[Path] = []
    asset_root = os.environ.get("MOCHI_ASSET_ROOT", "").strip()
    if asset_root:
        dirs.append(Path(asset_root) / "mochi" / "adapters" / "granddaughter")
    dirs.append(Path(__file__).resolve().parent.parent / "adapters" / "granddaughter")
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    dirs.append(base / "mochlings" / "granddaughter")
    return dirs


def _rms_norm(x: np.ndarray) -> np.ndarray:
    norm = math.sqrt(float(np.dot(x, x)) / float(x.shape[0]) + 1e-6)
    return x / norm


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - float(np.max(scores))
    exps = np.exp(shifted)
    return exps / float(np.sum(exps))


class DaughterModel:
    """Faithful pure-NumPy CPU runner for the Daughter (花兒) poetry model."""

    def __init__(self, meta: Dict[str, Any], weights_bytes: bytes) -> None:
        self.meta = meta
        self.page: str = str(meta["page"])
        self.tokens: List[str] = list(self.page)
        self.letters: Dict[str, int] = {ch: i for i, ch in enumerate(self.tokens)}
        cfg = meta["c"]
        self.vocab: int = int(cfg["vocab"])
        self.width: int = int(cfg["width"])
        self.period: int = int(cfg["period"])
        self.heads: int = int(cfg["heads"])
        self.layers: int = int(cfg["layers"])
        self.half: int = self.width // 2
        self.scale: float = 1.0 / math.sqrt(float(self.width))

        self.W: Dict[str, np.ndarray] = {}
        offset = 0
        for name, shape in meta["weights"]:
            rows, cols = int(shape[0]), int(shape[1])
            nbytes = rows * cols * 4
            arr = np.frombuffer(weights_bytes, dtype="<f4", count=rows * cols, offset=offset)
            self.W[name] = arr.astype(np.float64).reshape(rows, cols)
            offset += nbytes

        # Precompute input & output embeddings: (vocab, width)
        desc = self.W["descriptors"]  # (width, vocab)
        self.input_emb = (
            self.W["input.word"] + self.W["input.meaning"] @ desc
        ).T.copy()
        self.output_emb = (
            self.W["output.word"] + self.W["output.meaning"] @ desc
        ).T.copy()
        self.bias = self.W["bias"]  # (period, vocab)

    def _affinity(
        self,
        name: str,
        pos_idx: int,
        x: np.ndarray,
        memory: List[Dict[str, Any]],
    ) -> np.ndarray:
        now = len(memory) - 1
        q = self.W[f"{name}.q"] @ x
        k = self.W[f"{name}.k"] @ x
        nxt = k[: self.half].copy()
        if now > 0:
            k[: self.half] = memory[now - 1][name]["next"]
        else:
            k[: self.half] = 0.0
        memory[now][name] = {"k": k, "next": nxt}
        positions = self.W[f"position.{pos_idx}"]
        scores = np.empty(now + 1, dtype=np.float64)
        for then in range(now + 1):
            scores[then] = float(np.dot(q, memory[then][name]["k"])) * self.scale + float(
                positions[now, then]
            )
        return scores

    def _step(self, word: int, memory: List[Dict[str, Any]]) -> np.ndarray:
        note: Dict[str, Any] = {"word": word}
        memory.append(note)
        x = self.input_emb[word].copy()
        for li in range(self.layers):
            attn_in = _rms_norm(x)
            for hi in range(self.heads):
                hname = f"layers.{li}.heads.{hi}"
                scores = self._affinity(hname, hi, attn_in, memory)
                weights = _softmax(scores)
                memory[-1][hname]["v"] = self.W[f"{hname}.v"] @ attn_in
                v = np.zeros(self.width, dtype=np.float64)
                for then, w in enumerate(weights):
                    v += memory[then][hname]["v"] * float(w)
                x += self.W[f"{hname}.o"] @ v
            hidden = np.maximum(0.0, self.W[f"layers.{li}.first"] @ _rms_norm(x))
            x += self.W[f"layers.{li}.second"] @ hidden

        normed = _rms_norm(x)
        now = len(memory) - 1
        vocab_logits = self.output_emb @ normed + self.bias[now]
        repeat_logits = self._affinity("pointer", self.heads, normed, memory)
        both = _softmax(np.concatenate([vocab_logits, repeat_logits]))
        probs = both[: self.vocab].copy()
        for i, m in enumerate(memory):
            probs[int(m["word"])] += both[self.vocab + i]
        return np.log(np.maximum(probs, 1e-30))

    def generate(
        self,
        prompt: str = "~今夜的月",
        length: int = 36,
        temperature: float = 0.85,
        seed: int = 42,
    ) -> str:
        memory: List[Dict[str, Any]] = []
        last_logp: Optional[np.ndarray] = None

        def write_char(ch: str) -> None:
            nonlocal memory, last_logp
            if len(memory) == self.period:
                earlier = [m["word"] for m in memory[self.period // 2 :]]
                memory = []
                for w in earlier:
                    last_logp = self._step(w, memory)
            last_logp = self._step(self.letters.get(ch, 1), memory)

        for ch in prompt:
            write_char(ch)
        if last_logp is None:
            write_char("~")

        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        temp = max(0.05, float(temperature))
        out: List[str] = []
        for _ in range(max(1, int(length))):
            assert last_logp is not None
            lp = last_logp.copy()
            lp[1] = -np.inf  # exclude unknown char ＊
            probs = _softmax(lp / temp)
            tok_idx = int(rng.choice(self.vocab, p=probs))
            ch = self.tokens[tok_idx]
            if ch == "~" and len(out) >= 6:
                break
            out.append(ch)
            write_char(ch)
        return "".join(out).strip()


class DaughterNpc:
    """World-side controller for the Moon Pavilion NPCs:
    - Grand-Daughter (小花兒): bundled locally once trained; always at the pavilion.
    - Mother / Daughter (花兒): invited via opt-in local download; converses with
      Grand-Daughter by seeding each other's prompts from the previous line.
    """

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        granddaughter_dir: Optional[Path] = None,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else default_daughter_dir()
        self._gd_override = Path(granddaughter_dir) if granddaughter_dir is not None else None
        self._model: Optional[DaughterModel] = None
        self._gd_model: Optional[DaughterModel] = None
        self._prompt_idx: int = 0
        self._sample_seq: int = 0
        self._last_chime_sim: float = -1e9
        self.last_speaker: str = "花兒"
        self.last_poem: str = ""
        self.last_reply_speaker: str = ""
        self.last_reply_poem: str = ""
        self.last_prompt: str = ""
        self.last_mood: str = MOOD_MOON_CALM
        self.last_trigger_actor: str = ""
        self.last_error: str = ""
        self._try_load()
        self._try_load_granddaughter()

    @property
    def meta_path(self) -> Path:
        return self.data_dir / "meta.json"

    @property
    def weights_path(self) -> Path:
        return self.data_dir / "weights.f32"

    def is_installed(self) -> bool:
        return self._model is not None or self._try_load()

    def is_granddaughter_installed(self) -> bool:
        if self._gd_model is not None:
            return True
        candidates = [self._gd_override] if self._gd_override is not None else default_granddaughter_dirs()
        return any((d / "meta.json").is_file() and (d / "weights.f32").is_file() for d in candidates)

    def _try_load_granddaughter(self) -> bool:
        if self._gd_model is not None:
            return True
        candidates = [self._gd_override] if self._gd_override is not None else default_granddaughter_dirs()
        for d in candidates:
            mp, wp = d / "meta.json", d / "weights.f32"
            if mp.is_file() and wp.is_file():
                try:
                    self._gd_model = DaughterModel(json.loads(mp.read_text(encoding="utf-8")), wp.read_bytes())
                    return True
                except Exception:
                    continue
        return False

    def _try_load(self) -> bool:
        if self._model is not None:
            return True
        if not (self.meta_path.is_file() and self.weights_path.is_file()):
            return False
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            raw = self.weights_path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if sha != EXPECTED_WEIGHTS_SHA256:
                raise ValueError(f"Weight SHA-256 mismatch on load: expected {EXPECTED_WEIGHTS_SHA256}, got {sha}")
            self._model = DaughterModel(meta, raw)
            self.last_error = ""
            return True
        except Exception as exc:
            self.last_error = f"Could not load Daughter weights: {exc}"
            self._model = None
            return False

    @staticmethod
    def _read_bounded(resp: Any, max_bytes: int, deadline: float) -> bytes:
        chunks: List[bytes] = []
        total = 0
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("Download exceeded total wall-clock deadline")
            chunk = resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Downloaded payload exceeded safety limit ({max_bytes} bytes)")
            chunks.append(chunk)
        return b"".join(chunks)

    def _fetch_from_openai(self, timeout: float, deadline: float) -> Tuple[Dict[str, Any], bytes]:
        req = urllib.request.Request(
            SAMPLER_URL,
            headers={"User-Agent": "Mochlings/0.5 (Daughter-Optional-Downloader)"},
        )
        with urllib.request.urlopen(req, timeout=min(timeout, max(1.0, deadline - time.monotonic()))) as resp:
            html = self._read_bounded(resp, 12 * 1024 * 1024, deadline).decode("utf-8")
        m_meta = re.search(r"const meta = (\{.*?\});", html)
        m_pack = re.search(r"const packed = '([^']+)';", html)
        if not m_meta or not m_pack:
            raise ValueError("Could not locate Daughter metadata/weights in sampler HTML")
        return json.loads(m_meta.group(1)), base64.b64decode(m_pack.group(1))

    def _fetch_from_hf_backup(self, timeout: float, deadline: float) -> Tuple[Dict[str, Any], bytes]:
        headers = {"User-Agent": "Mochlings/0.5 (Daughter-Optional-Downloader)"}
        req_cfg = urllib.request.Request(HF_BACKUP_CONFIG_URL, headers=headers)
        with urllib.request.urlopen(req_cfg, timeout=min(timeout, max(1.0, deadline - time.monotonic()))) as resp:
            hf_cfg = json.loads(self._read_bounded(resp, 512 * 1024, deadline).decode("utf-8"))
        req_w = urllib.request.Request(HF_BACKUP_WEIGHTS_URL, headers=headers)
        with urllib.request.urlopen(req_w, timeout=min(timeout, max(1.0, deadline - time.monotonic()))) as resp:
            st_bytes = self._read_bounded(resp, 4 * 1024 * 1024, deadline)
        if len(st_bytes) < 8:
            raise ValueError("Invalid safetensors payload from Hugging Face backup")
        hdr_len = struct.unpack("<Q", st_bytes[:8])[0]
        if hdr_len > 1024 * 1024 or 8 + hdr_len > len(st_bytes):
            raise ValueError("Corrupt safetensors header length")
        st_hdr = json.loads(st_bytes[8 : 8 + hdr_len].decode("utf-8"))
        raw = st_bytes[8 + hdr_len :]
        tensors = sorted(
            ((k, v) for k, v in st_hdr.items() if k != "__metadata__"),
            key=lambda kv: int(kv[1]["data_offsets"][0]),
        )
        meta = {
            "page": "".join(hf_cfg["vocab"]),
            "c": hf_cfg["config"],
            "weights": [[k, list(v["shape"])] for k, v in tensors],
        }
        return meta, raw

    def install_from_openai(self, timeout: float = 30.0) -> Dict[str, Any]:
        """Opt-in user-triggered download of Daughter weights to local data dir.

        Tries OpenAI's official sampler CDN first; if unavailable, falls back to
        the Hugging Face mirror (Sauers/daughter-eim1). Enforces byte limits,
        wall-clock deadline, exact SHA-256 verification, and model validation
        before atomically committing files to disk.
        """
        try:
            deadline = time.monotonic() + timeout
            source = "openai"
            try:
                meta, raw = self._fetch_from_openai(timeout, deadline)
            except Exception as primary_exc:
                try:
                    meta, raw = self._fetch_from_hf_backup(timeout, deadline)
                    source = "huggingface-backup"
                except Exception as backup_exc:
                    raise RuntimeError(
                        f"Primary source failed ({primary_exc}); backup failed ({backup_exc})"
                    ) from backup_exc
            sha = hashlib.sha256(raw).hexdigest()
            if sha != EXPECTED_WEIGHTS_SHA256:
                raise ValueError(f"Weight SHA-256 mismatch: expected {EXPECTED_WEIGHTS_SHA256}, got {sha}")
            # Validate full model construction BEFORE committing anything to disk
            model = DaughterModel(meta, raw)
            self.data_dir.mkdir(parents=True, exist_ok=True)
            tmp_meta = self.data_dir / "meta.json.tmp"
            tmp_w = self.data_dir / "weights.f32.tmp"
            tmp_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            tmp_w.write_bytes(raw)
            os.replace(tmp_meta, self.meta_path)
            os.replace(tmp_w, self.weights_path)
            (self.data_dir / "weights.f32.sha256").write_text(f"{sha}  weights.f32\n", encoding="utf-8")
            self._model = model
            self.last_error = ""
            return {"ok": True, "installed": True, "source": source, "sha256": sha, "bytes": len(raw)}
        except Exception as exc:
            self.last_error = str(exc)
            return {"ok": False, "installed": self.is_installed(), "error": str(exc)}

    def recite(
        self,
        prompt: Optional[str] = None,
        *,
        length: int = 28,
        temperature: float = 0.85,
        seed: Optional[int] = None,
        trigger_actor: str = "",
    ) -> Dict[str, Any]:
        """Sample a poem (or Mother <-> Grand-Daughter poetic exchange if both are present)."""
        has_mother = self._try_load() and self._model is not None
        has_gd = self._try_load_granddaughter() and self._gd_model is not None
        if not has_mother and not has_gd:
            return {
                "installed": False,
                "granddaughter_installed": False,
                "speaker": "",
                "prompt": "",
                "poem": "",
                "reply_speaker": "",
                "reply_poem": "",
                "mood": MOOD_MOON_CALM,
                "seq": self._sample_seq,
                "error": self.last_error,
            }
        chosen_prompt = prompt if prompt else DEFAULT_PROMPTS[self._prompt_idx % len(DEFAULT_PROMPTS)]
        self._prompt_idx += 1
        self._sample_seq += 1
        use_seed = int(seed) if seed is not None else (20261217 + self._sample_seq * 137)
        opening = chosen_prompt.lstrip("~")

        if has_mother and has_gd:
            assert self._model is not None and self._gd_model is not None
            # Alternate who initiates; the other replies seeded from her closing characters
            if self._sample_seq % 2 == 1:
                first_name, first_model = "小花兒", self._gd_model
                second_name, second_model = "花兒", self._model
            else:
                first_name, first_model = "花兒", self._model
                second_name, second_model = "小花兒", self._gd_model
            first_line = (opening + first_model.generate(chosen_prompt, length=length, temperature=temperature, seed=use_seed)).strip()
            reply_prompt = _extract_reply_prompt(first_line, second_model)
            reply_seed = _seed_from_text(first_line, salt=self._sample_seq)
            reply_line = (reply_prompt.lstrip("~") + second_model.generate(reply_prompt, length=max(16, length - 4), temperature=temperature, seed=reply_seed)).strip()
            self.last_speaker = first_name
            self.last_poem = first_line
            self.last_reply_speaker = second_name
            self.last_reply_poem = reply_line
        elif has_mother:
            assert self._model is not None
            self.last_speaker = "花兒"
            self.last_poem = (opening + self._model.generate(chosen_prompt, length=length, temperature=temperature, seed=use_seed)).strip()
            self.last_reply_speaker = ""
            self.last_reply_poem = ""
        else:
            assert self._gd_model is not None
            self.last_speaker = "小花兒"
            self.last_poem = (opening + self._gd_model.generate(chosen_prompt, length=length, temperature=temperature, seed=use_seed)).strip()
            self.last_reply_speaker = ""
            self.last_reply_poem = ""

        self.last_prompt = opening
        self.last_mood = classify_poem_mood(self.last_poem + self.last_reply_poem)
        self.last_trigger_actor = trigger_actor
        return self.snapshot()

    def step_pavilion_chime(
        self,
        habitat: Any,
        actors: Any,
        sim_clock: float,
    ) -> Optional[Dict[str, Any]]:
        """World-side chime/threshold reaction when a Mochling visits or plays near the Moon Pavilion.

        Respects all AGENTS.md invariants: zero neural leakage, zero silent physiology edits.
        On ``warm_joy`` poems, may give a nearby loose toy a gentle playful nudge toward the visitor.
        """
        if (sim_clock - self._last_chime_sim) < PAVILION_COOLDOWN_S:
            return None
        if not (self.is_installed() or self.is_granddaughter_installed()):
            return None
        if float(getattr(habitat, "width", 16.0)) < 42.0:
            return None

        visitor_id = ""
        visitor_sleeping = False
        visitor_pos = None
        for actor in actors:
            st = getattr(actor, "state", None)
            pos = getattr(st, "position", None) if st is not None else None
            if pos is None:
                continue
            if abs(float(pos.x) - PAVILION_X) <= PAVILION_RADIUS_M and float(pos.y) >= float(habitat.height) - 3.2:
                visitor_id = str(getattr(actor, "id", ""))
                visitor_sleeping = bool(getattr(st, "is_sleeping", False))
                visitor_pos = pos
                break
        if not visitor_id:
            return None

        self._last_chime_sim = sim_clock
        prompt = (
            LULLABY_PROMPTS[self._sample_seq % len(LULLABY_PROMPTS)]
            if visitor_sleeping
            else None
        )
        res = self.recite(prompt=prompt, length=24, trigger_actor=visitor_id)
        # On warm_joy, gently roll a nearby loose toy/ball back toward the visiting Mochling
        if res.get("mood") == MOOD_WARM_JOY and visitor_pos is not None:
            entities = getattr(habitat, "entities", {}) or {}
            held_id = getattr(habitat, "held_entity_id", None)
            for eid, ent in entities.items():
                if eid == held_id:
                    continue
                kind = str(getattr(getattr(ent, "kind", ""), "value", getattr(ent, "kind", ""))).lower()
                if kind != "toy":
                    continue
                epos = getattr(ent, "position", None)
                if epos is not None and abs(float(epos.x) - PAVILION_X) <= 3.2:
                    vel = getattr(ent, "velocity", None)
                    if vel is not None and hasattr(vel, "x"):
                        direction = 1.0 if float(visitor_pos.x) >= float(epos.x) else -1.0
                        vel.x = direction * 1.4
                    break
        return res

    def snapshot(self) -> Dict[str, Any]:
        return {
            "installed": self.is_installed(),
            "granddaughter_installed": self.is_granddaughter_installed(),
            "speaker": self.last_speaker,
            "poem": self.last_poem,
            "poem_gloss": gloss_chinese_poem(self.last_poem),
            "reply_speaker": self.last_reply_speaker,
            "reply_poem": self.last_reply_poem,
            "reply_gloss": gloss_chinese_poem(self.last_reply_poem),
            "prompt": self.last_prompt,
            "mood": self.last_mood,
            "trigger_actor": self.last_trigger_actor,
            "seq": self._sample_seq,
            "error": self.last_error,
        }
