"""韩语点词释义：没有本地韩中词典，由 AI 还原原形并给出常用义项。

结果按语节缓存在进程内存里（同一个词在课程里会反复出现）。AI 不可用或
计费模式下不静默调用，返回 found=False，前端显示"暂无释义"并仍可看语境义。
"""
from __future__ import annotations

import threading
from collections import OrderedDict

from prompts import KO_WORD_GLOSS_PROMPT
from webapp.runtime import ai_config, credit_meter
from webapp.services.ai_json import json_completion_kwargs, parse_ai_json
from webapp.services.language_support import KOREAN_WORD_RE, has_hangul

_CACHE_LIMIT = 2048
_CACHE: OrderedDict[str, dict] = OrderedDict()
_CACHE_LOCK = threading.Lock()
KO_POS = (
    "名词", "代词", "数词", "动词", "形容词", "副词", "冠形词", "感叹词", "助词", "词尾", "短语",
)


def _clean(value, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def normalize_korean_word(word: str) -> str:
    """取语节里的韩语部分：去掉标点，保留夹带的数字/拉丁字母（10년、vlog를）。"""
    match = KOREAN_WORD_RE.search(str(word or ""))
    return match.group(0).lower() if match else ""


def lookup_available() -> bool:
    return bool(ai_config.AI_API_KEY) and not credit_meter.billing_active()


def lookup_korean_word(word: str) -> dict:
    """返回与英语查词相同形状的结果：word / lemma / meaning / phonetic / found / source，另含 pos、form。"""
    surface = normalize_korean_word(word)
    empty = {"word": surface, "lemma": surface, "meaning": "", "phonetic": "",
             "pos": "", "form": "", "found": False, "language": "ko"}
    if not surface or not has_hangul(surface):
        return empty
    with _CACHE_LOCK:
        if surface in _CACHE:
            _CACHE.move_to_end(surface)
            return dict(_CACHE[surface])
    if not lookup_available():
        return empty
    response = ai_config.client.chat.completions.create(
        **json_completion_kwargs(
            KO_WORD_GLOSS_PROMPT.format(word=surface), temperature=0.1, max_tokens=200,
        ),
    )
    payload = parse_ai_json(response.choices[0])
    meaning = _clean(payload.get("meaning"), 60)
    if not meaning:
        return empty
    lemma = normalize_korean_word(payload.get("lemma")) or surface
    pos = _clean(payload.get("pos"), 6)
    result = {
        **empty,
        "lemma": lemma,
        "meaning": meaning,
        "pos": pos if pos in KO_POS else "",
        "form": _clean(payload.get("form"), 60) if lemma != surface else "",
        "found": True,
        "source": "external",
    }
    with _CACHE_LOCK:
        _CACHE[surface] = result
        while len(_CACHE) > _CACHE_LIMIT:
            _CACHE.popitem(last=False)
    return dict(result)
