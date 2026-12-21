"""课程学习语言（en / ko）的判定与提示词适配。

英语是默认语言，所有原有逻辑保持不变；只有识别为韩语时才切换到韩语提示词。
语言判定两条路：
- 课程级：v2_lessons.language（导入 YouTube 时按视频原语言写入）。
- 文本级：文本里有韩文字母就视为韩语。AI 接口的请求体只带句子/单词，
  按文本判定可以让这些接口无需前端额外传参就自动切换。
"""
from __future__ import annotations

import re

SUPPORTED_LANGUAGES = ("en", "ko")
DEFAULT_LANGUAGE = "en"

# 韩文音节 + 字母（兼容字母、组合字母）
HANGUL_CHARS = "\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f"
HANGUL_RE = re.compile(f"[{HANGUL_CHARS}]")
# 韩语"词"（语节）：韩文 + 可能夹杂的拉丁字母/数字，如 "10년"、"vlog를"
KOREAN_WORD_RE = re.compile(f"[{HANGUL_CHARS}A-Za-z0-9]*[{HANGUL_CHARS}][{HANGUL_CHARS}A-Za-z0-9]*")

LANGUAGE_NAMES_CN = {"en": "英语", "ko": "韩语"}


def has_hangul(text) -> bool:
    return bool(HANGUL_RE.search(str(text or "")))


def normalize_language(value) -> str:
    code = str(value or "").strip().lower()[:2]
    return code if code in SUPPORTED_LANGUAGES else DEFAULT_LANGUAGE


def detect_text_language(*texts) -> str:
    return "ko" if any(has_hangul(text) for text in texts) else DEFAULT_LANGUAGE


def request_language(data: dict | None, *texts) -> str:
    """AI 接口的语言：请求体显式 language 优先，否则按文本判定。"""
    explicit = str((data or {}).get("language") or "").strip().lower()
    if explicit in SUPPORTED_LANGUAGES:
        return explicit
    return detect_text_language(*texts)


def lesson_language(lesson: dict | None) -> str:
    return normalize_language((lesson or {}).get("language"))


# 给沿用英语版提示词的接口加的前置说明：把"英语/English"理解为韩语。
KOREAN_DIRECTIVE = """\
【语言说明：本课学习语言是韩语】
学习者是以中文为母语的韩语学习者。下面的任务说明原本为英语学习编写：
请把其中的"英语 / English / 英文"一律理解为"韩语 / 한국어"，字段名里的 english / en 也表示韩语内容。
- 原句、目标表达、例句、参考答案、改写都用自然的韩语（按场景选择合适的语体：해요체 / 합니다체 / 반말）。
- 讲解、反馈和说明一律用简体中文。
- 不讨论英语特有的现象（冠词、时态一致、IPA 连读等）；需要时改讲韩语的助词、词尾、语体与敬语、音变。
- 输出格式（JSON 字段、结构）严格保持原要求不变。

"""


def adapt_prompt(prompt: str, language: str) -> str:
    """英语版提示词按语言加前置说明；英语原样返回。"""
    return KOREAN_DIRECTIVE + prompt if language == "ko" else prompt
