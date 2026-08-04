"""
OpenRouter client — free models only, multi-model fallback, budget-aware,
schema-validated, optional self-consistency for high-stakes calls.

Honesty contract (mirrors the rest of the project):
- No API key, or the http client unavailable -> every public method is a
  silent no-op (never raises, never fabricates a result).
- The LLM never outputs a raw trading action, price, or leverage — only
  bounded classification scores or condition-primitive proposals from a
  fixed vocabulary (enforced by callers via schema_validator).
- Every response is JSON-schema-validated and numeric fields are clamped to
  their valid range regardless of what the model said; malformed JSON is
  treated as a failed attempt, never "fixed" by re-prompting.
- OpenRouter's free-model (`:free`) rate limit is ACCOUNT-WIDE, not per
  model (50/day with no purchased credits, 1000/day after a one-time >=$10
  top-up) — rotating models protects against a single model being down, it
  does NOT multiply the daily budget. Every call checks remaining budget
  first and is logged to Store regardless of outcome.
- The free-model catalog changes too often to hardcode — it is discovered
  live via GET /models and cached for an hour.
"""
import json
import os
import time
from loguru import logger

try:
    import httpx
    _HTTPX_AVAILABLE = True
except ImportError:
    _HTTPX_AVAILABLE = False

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
DAILY_LIMIT_HINT = 1000       # UI hint only — real cap is account-side (50 or 1000)
CIRCUIT_BREAKER_N = 3         # consecutive bad responses before a model is excluded
CIRCUIT_COOLDOWN_SEC = 3600   # how long an excluded model stays excluded
MODEL_CACHE_TTL_SEC = 3600    # free-model catalog cache
CAPABLE_MIN_CONTEXT = 100_000 # heuristic: "capable" tier = larger-context free models
MAX_SEEN_HEADLINES = 500

# Emergency-only fallback. The live /models catalog is always preferred; this
# list only keeps the desk from going blind when catalog discovery itself fails.
STATIC_FREE_MODEL_FALLBACKS = [
    "deepseek/deepseek-r1-0528:free",
    "deepseek/deepseek-chat-v3-0324:free",
    "qwen/qwen3-235b-a22b:free",
    "qwen/qwen3-30b-a3b:free",
    "mistralai/mistral-small-3.2-24b-instruct:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemini-2.0-flash-exp:free",
    "moonshotai/kimi-k2:free",
]


def _clamp(value, lo: float = -1.0, hi: float = 1.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(lo, min(hi, v))


def _extract_json(text: str | None):
    """Parse a model's JSON reply, tolerating a ```json fenced block."""
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:]
        t = t.strip()
    try:
        return json.loads(t)
    except (json.JSONDecodeError, TypeError):
        return None


def _news_sentiment_schema(parsed) -> dict | None:
    """{headline: score} with every score clamped to [-1, 1]."""
    if not isinstance(parsed, dict) or not parsed:
        return None
    out = {k: _clamp(v) for k, v in parsed.items() if isinstance(k, str)}
    return out or None


class OpenRouterClient:
    def __init__(self, store, api_key: str | None = None,
                 base_url: str | None = None,
                 pinned_models: list[str] | None = None,
                 extra_body: dict | None = None,
                 name: str = "OpenRouterClient"):
        """Default: OpenRouter free-model discovery. With `base_url` +
        `pinned_models` the same client speaks to any OpenAI-compatible
        provider (e.g. z.ai GLM for the gatekeeper) with a FIXED model list
        — no catalog discovery, no free-tier roulette. `extra_body` is
        merged into every request payload (e.g. GLM's thinking switch)."""
        self.store = store
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.base_url = (base_url or OPENROUTER_BASE).rstrip("/")
        self.pinned_models = [m for m in (pinned_models or []) if m]
        self.extra_body = extra_body or {}
        self.name = name
        self.enabled = bool(self.api_key) and _HTTPX_AVAILABLE
        self._model_cache: dict[str, tuple[float, list[str]]] = {}
        self._fail_counts: dict[str, int] = {}
        self._tripped_until: dict[str, float] = {}
        self._account_blocked_until = 0.0
        self._account_block_reason = ""
        self._seen_headlines: set[str] = set()
        logger.info(f"[LLM] {self.name} {'enabled' if self.enabled else 'disabled'}"
                    + (f" (pinned: {','.join(self.pinned_models)})" if self.pinned_models else "")
                    + ("" if self.enabled else " (no key or httpx unavailable)"))

    # ── budget ──
    async def remaining_budget(self) -> int:
        used = self.store.count_llm_calls_today()
        return max(0, DAILY_LIMIT_HINT - used)

    async def has_budget(self, reserve: int = 1) -> bool:
        if self._account_blocked_until and time.monotonic() < self._account_blocked_until:
            return False
        return await self.remaining_budget() >= reserve

    def daily_limit_hint(self) -> int:
        return DAILY_LIMIT_HINT

    # ── circuit breaker ──
    def _is_circuit_open(self, model: str) -> bool:
        until = self._tripped_until.get(model)
        return until is not None and time.monotonic() < until

    def _record_result(self, model: str, ok: bool) -> None:
        if ok:
            self._fail_counts[model] = 0
            return
        self._fail_counts[model] = self._fail_counts.get(model, 0) + 1
        if self._fail_counts[model] >= CIRCUIT_BREAKER_N:
            self._tripped_until[model] = time.monotonic() + CIRCUIT_COOLDOWN_SEC
            self._fail_counts[model] = 0
            logger.warning(f"[LLM] Circuit breaker tripped for {model} "
                           f"— excluded for {CIRCUIT_COOLDOWN_SEC}s")

    def circuit_status(self) -> list[str]:
        now = time.monotonic()
        return [m for m, until in self._tripped_until.items() if now < until]

    def health(self) -> dict:
        return {
            "enabled": self.enabled,
            "calls_today": self.store.count_llm_calls_today() if self.enabled else 0,
            "daily_limit_hint": DAILY_LIMIT_HINT,
            "circuit_tripped": self.circuit_status(),
            "account_blocked": time.monotonic() < self._account_blocked_until,
            "account_block_reason": self._account_block_reason,
        }

    # ── model discovery (live, never hardcoded) ──
    async def _models_for_tier(self, tier: str) -> list[str]:
        if not self.enabled:
            return []
        if self.pinned_models:
            # A pinned (paid) client never falls back to the free catalog —
            # the whole point is a KNOWN model answering reliably.
            return list(self.pinned_models)
        cached = self._model_cache.get(tier)
        now = time.monotonic()
        if cached and (now - cached[0]) < MODEL_CACHE_TTL_SEC:
            return cached[1]
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(f"{OPENROUTER_BASE}/models")
            resp.raise_for_status()
            data = resp.json().get("data", [])
        except Exception as e:
            logger.warning(f"[LLM] Failed to fetch model list: {e}")
            return cached[1] if cached else list(STATIC_FREE_MODEL_FALLBACKS)

        free = [m for m in data
                if (m.get("pricing", {}).get("prompt") == "0"
                    and m.get("pricing", {}).get("completion") == "0")
                or str(m.get("id", "")).endswith(":free")]

        if tier == "capable":
            picked = [m["id"] for m in free if (m.get("context_length") or 0) >= CAPABLE_MIN_CONTEXT]
            picked = picked or [m["id"] for m in free]
        else:
            picked = [m["id"] for m in free]

        picked = list(dict.fromkeys(picked + STATIC_FREE_MODEL_FALLBACKS))[:30]
        self._model_cache[tier] = (now, picked)
        return picked

    async def model_pool(self, tier: str = "capable", max_models: int = 5,
                         env_var: str = "OPENROUTER_COUNCIL_MODELS") -> list[str]:
        """Public model picker for multi-model workflows.

        The free catalog changes frequently, so callers may either set an
        explicit comma-separated env override or use the discovered free list.
        """
        if not self.enabled:
            return []
        override = os.getenv(env_var, "").strip()
        if override:
            models = [m.strip() for m in override.split(",") if m.strip()]
        else:
            models = await self._models_for_tier(tier)
        models = list(dict.fromkeys(models))
        available = [m for m in models if not self._is_circuit_open(m)]
        reserve = [m for m in STATIC_FREE_MODEL_FALLBACKS
                   if m not in available and not self._is_circuit_open(m)]
        return (available + reserve)[:max_models]

    # ── low-level call ──
    def _block_account(self, reason: str, seconds: int = 900) -> None:
        self._account_blocked_until = time.monotonic() + seconds
        self._account_block_reason = reason
        logger.warning(f"[LLM] Account temporarily blocked: {reason} ({seconds}s)")

    async def _chat_completion(self, model: str, system: str, user: str,
                               timeout: float = 20.0) -> str | None:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.2,
            "max_tokens": 1024,
        }
        if self.base_url == OPENROUTER_BASE:
            payload["route"] = "fallback"   # OpenRouter-specific
        payload.update(self.extra_body)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{self.base_url}/chat/completions",
                                         headers=headers, json=payload)
            if resp.status_code in (401, 402, 403):
                self._block_account(f"http_{resp.status_code}", seconds=1800)
                return None
            if resp.status_code in (408, 429, 502, 503):
                retry_after = resp.headers.get("Retry-After")
                try:
                    cooldown = int(float(retry_after)) if retry_after else 300
                except ValueError:
                    cooldown = 300
                self._tripped_until[model] = time.monotonic() + min(max(cooldown, 60), CIRCUIT_COOLDOWN_SEC)
                logger.warning(f"[LLM] {model}: HTTP {resp.status_code}, cooling down {cooldown}s")
                return None
            if resp.status_code != 200:
                logger.warning(f"[LLM] {model}: HTTP {resp.status_code}")
                return None
            data = resp.json()
            choice = (data.get("choices") or [{}])[0]
            if choice.get("error"):
                logger.warning(f"[LLM] {model}: choice error {choice.get('error')}")
                return None
            return choice.get("message", {}).get("content")
        except Exception as e:
            logger.warning(f"[LLM] {model} call failed: {e}")
            return None

    # ── JSON call with fallback chain ──
    async def call_json(self, task: str, system: str, user: str, schema_validator,
                        tier: str = "fast", max_models: int = 3) -> dict | None:
        if not self.enabled:
            return None
        if not await self.has_budget():
            logger.info(f"[LLM] {task}: daily budget exhausted, skipping")
            return None
        models = await self._models_for_tier(tier)
        if not models:
            return None
        for model in models[:max_models]:
            if self._is_circuit_open(model):
                continue
            raw = await self._chat_completion(model, system, user)
            parsed = _extract_json(raw)
            validated = None
            if parsed is not None:
                try:
                    validated = schema_validator(parsed)
                except Exception:
                    validated = None
            ok = validated is not None
            self.store.add_llm_call(model, task, ok)
            self._record_result(model, ok)
            if ok:
                return validated
        return None

    async def call_json_model(self, task: str, model: str, system: str, user: str,
                              schema_validator, timeout: float = 20.0) -> dict | None:
        """JSON call pinned to one model, used by council-style deliberation."""
        packed = await self.call_json_model_fallback(
            task=task,
            models=[model],
            system=system,
            user=user,
            schema_validator=schema_validator,
            timeout=timeout,
            max_attempts=1,
        )
        return packed.get("result") if packed else None

    async def call_json_model_fallback(self, task: str, models: list[str], system: str,
                                       user: str, schema_validator,
                                       timeout: float = 20.0,
                                       max_attempts: int = 4) -> dict:
        """Try several free models until one returns valid schema-checked JSON.

        Returns a diagnostic packet so the UI can show which models failed and
        which one replaced them.
        """
        attempts = []
        if not self.enabled:
            return {"result": None, "model": None, "attempts": attempts, "error": "llm_disabled"}
        for model in list(dict.fromkeys(models))[:max_attempts]:
            if not await self.has_budget():
                attempts.append({"model": model, "ok": False, "reason": "budget_or_account_block"})
                logger.info(f"[LLM] {task}: budget/account block, skipping fallback chain")
                break
            if self._is_circuit_open(model):
                attempts.append({"model": model, "ok": False, "reason": "circuit_open"})
                continue
            raw = await self._chat_completion(model, system, user, timeout=timeout)
            parsed = _extract_json(raw)
            validated = None
            reason = "invalid_json"
            if raw is None:
                reason = "no_content_or_http_error"
            elif parsed is not None:
                try:
                    validated = schema_validator(parsed)
                except Exception:
                    validated = None
                reason = "schema_rejected" if validated is None else "ok"
            ok = validated is not None
            self.store.add_llm_call(model, task, ok)
            self._record_result(model, ok)
            attempts.append({"model": model, "ok": ok, "reason": reason})
            if ok:
                return {"result": validated, "model": model, "attempts": attempts, "error": None}
        return {"result": None, "model": None, "attempts": attempts, "error": "no_valid_model"}

    # ── self-consistent JSON call (rare, high-stakes only) ──
    async def call_json_self_consistent(self, task: str, system: str, user: str,
                                        schema_validator, agree_fn,
                                        tier: str = "capable") -> dict | None:
        if not self.enabled:
            return None
        if not await self.has_budget(reserve=2):
            logger.info(f"[LLM] {task}: insufficient budget for self-consistency check")
            return None
        models = await self._models_for_tier(tier)
        available = [m for m in models if not self._is_circuit_open(m)]
        if len(available) < 2:
            return None
        results = []
        for model in available[:2]:
            raw = await self._chat_completion(model, system, user)
            parsed = _extract_json(raw)
            validated = None
            if parsed is not None:
                try:
                    validated = schema_validator(parsed)
                except Exception:
                    validated = None
            ok = validated is not None
            self.store.add_llm_call(model, task, ok)
            self._record_result(model, ok)
            results.append(validated)
        a, b = results
        if a is not None and b is not None and agree_fn(a, b):
            return a
        return None

    # ── news sentiment (grounded: only scores headlines we actually sent) ──
    async def classify_news_sentiment(self, headlines: list[str]) -> dict[str, float] | None:
        if not self.enabled:
            return None
        new_headlines = [h for h in headlines if h not in self._seen_headlines]
        if not new_headlines:
            return {}
        system = (
            "You classify crypto news headline sentiment. For EACH headline given, "
            "output a sentiment score from -1.0 (very bearish) to 1.0 (very bullish), "
            "0.0 if neutral or unrelated to crypto markets. Respond with ONLY a JSON "
            "object mapping each exact headline text to its score — no markdown, "
            "no explanation, no extra keys."
        )
        user = json.dumps(new_headlines, ensure_ascii=False)
        result = await self.call_json("news_sentiment", system, user,
                                      _news_sentiment_schema, tier="fast")
        if result is None:
            return {}
        # Grounding: only accept scores for headlines we actually asked about
        result = {h: result[h] for h in new_headlines if h in result}
        self._seen_headlines.update(result.keys())
        if len(self._seen_headlines) > MAX_SEEN_HEADLINES:
            self._seen_headlines = set(list(self._seen_headlines)[-300:])
        return result
