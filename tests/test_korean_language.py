"""韩语课程（阶段 2）：语言判定、提示词切换、韩语查词与生词存储。"""
import json
import os
import sys
from types import SimpleNamespace

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))


def _fake_client(payload, calls):
    def create(**kwargs):
        calls.append(kwargs)
        message = SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _prompt(call):
    return call["messages"][-1]["content"]


def test_language_detection_and_prompt_adaptation():
    from webapp.services.language_support import adapt_prompt, request_language

    assert request_language({}, "Hello there.") == "en"
    assert request_language({}, "포기했어요.") == "ko"
    assert request_language({"language": "en"}, "포기했어요.") == "en"
    assert adapt_prompt("X {a}", "en") == "X {a}"
    adapted = adapt_prompt("X {a}", "ko")
    assert adapted.endswith("X {a}") and "韩语" in adapted
    # 前置说明不能含有 format 占位符
    assert adapted.format(a=1).endswith("X 1")


def test_korean_vocab_normalization_and_sentence_match():
    import db

    assert db.normalize_vocab_target("다이어트를", lemma="다이어트") == "다이어트"
    assert db.normalize_vocab_target("10년!") == "10년"
    assert db.normalize_vocab_target("Hello!") == "hello"
    assert db.sentence_contains_word("저도 포기했어요.", "포기하다")
    assert db.sentence_contains_word("다이어트들 뭐", "다이어트")
    assert not db.sentence_contains_word("춤도 잘 추고", "예쁘다")


def test_korean_word_lookup_goes_to_ai_gloss(monkeypatch):
    from webapp.services import korean_words, v2_vocab

    calls = []
    monkeypatch.setattr(korean_words, "_CACHE", korean_words.OrderedDict())
    monkeypatch.setattr(korean_words, "lookup_available", lambda: True)
    monkeypatch.setattr(korean_words.ai_config, "client", _fake_client(
        {"lemma": "포기하다", "meaning": "放弃", "pos": "动词", "form": "포기하다 + -았어요"}, calls))

    result = v2_vocab.lookup_word_meaning("포기했어요.", allow_external_fallback=True)

    assert result["word"] == "포기했어요"
    assert result["lemma"] == "포기하다"
    assert result["meaning"] == "放弃"
    assert result["pos"] == "动词"
    assert result["found"] is True
    assert "포기했어요" in _prompt(calls[0])
    # 第二次命中缓存，不再调用 AI
    v2_vocab.lookup_word_meaning("포기했어요")
    assert len(calls) == 1


def test_korean_context_meaning_uses_korean_prompt(monkeypatch):
    from webapp.services import word_context

    calls = []
    monkeypatch.setattr(word_context, "_CACHE", word_context.OrderedDict())
    monkeypatch.setattr(word_context, "context_meaning_available", lambda: True)
    monkeypatch.setattr(word_context.ai_config, "client", _fake_client(
        {"meaning": "放弃了", "pos": "动词", "note": "포기하다 + -았어요：过去时"}, calls))

    result = word_context.lookup_context_meaning("포기했어요", "아니에요. 포기했어요.")

    assert result == {"meaning": "放弃了", "pos": "动词", "note": "포기하다 + -았어요：过去时"}
    assert "韩中词典编辑" in _prompt(calls[0])


def test_oral_analysis_switches_to_korean_prompt(monkeypatch):
    from fastapi_server import create_app
    from webapp.fastapi_routes import ai

    sentence = "저도 이제 한 10년 됐어요."
    payload = {
        "schema": "chunks_v3", "text_style": "spoken_natural", "sentence_gist": "我也差不多十年了。",
        "cefr_level": "A2",
        "chunks": [{"text": "됐어요", "coach": "conversation", "chunk_type": "sentence_ending",
                    "base_form": "N이/가 되다", "meaning_cn": "已经（有）了", "nuance": "陈述时间经过"}],
        "transfer": {}, "no_chunk_reason": "",
    }
    calls = []
    monkeypatch.setattr(ai.ai_config, "client", _fake_client(payload, calls))

    response = TestClient(create_app()).post("/api/oral-analysis", json={"english": sentence})

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["chunks"][0]["chunk_type"] == "sentence_ending"
    assert data["chunks"][0]["coach"] == "conversation"
    assert "韩语原句" in _prompt(calls[0])


def test_english_oral_analysis_keeps_english_prompt(monkeypatch):
    from fastapi_server import create_app
    from webapp.fastapi_routes import ai

    calls = []
    payload = {"schema": "chunks_v3", "chunks": [], "no_chunk_reason": "无"}
    monkeypatch.setattr(ai.ai_config, "client", _fake_client(payload, calls))

    TestClient(create_app()).post("/api/oral-analysis", json={"english": "I mean, it works."})

    assert "英文原句" in _prompt(calls[0]) and "韩语" not in _prompt(calls[0])


def test_analyze_word_uses_korean_coach(tmp_path, monkeypatch):
    import db
    from fastapi_server import create_app
    from webapp.fastapi_routes import ai

    monkeypatch.setattr(db, "DB_PATH", tmp_path / "vocab.db")
    payload = {
        "schema": "word_coach_v1", "language": "ko", "word": "포기했어요", "lemma": "포기하다",
        "basic_meaning": "放弃", "contextual_meaning": "此处是过去时“放弃了”",
        "recognition": {"morphology": {"splittable": True, "parts": [
            {"part": "포기", "type": "hanja", "meaning": "抛弃"},
            {"part": "-았어요", "type": "ending", "meaning": "过去时 해요体"}]}},
        "concept": {"core_en": "하려던 일을 그만두다", "core_cn": "放弃原本打算做的事"},
    }
    calls = []
    monkeypatch.setattr(ai.ai_config, "client", _fake_client(payload, calls))

    response = TestClient(create_app()).post(
        "/analyze-word", json={"word": "포기했어요", "sentence": "아니에요. 포기했어요."})

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["language"] == "ko" and data["lemma"] == "포기하다"
    assert [p["type"] for p in data["recognition"]["morphology"]["parts"]] == ["hanja", "ending"]
    assert "韩语词汇教练" in _prompt(calls[0])


def test_hint_prompt_gets_korean_directive(monkeypatch):
    from fastapi_server import create_app
    from webapp.fastapi_routes import ai

    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="提示"))])

    monkeypatch.setattr(ai.ai_config, "client",
                        SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    client = TestClient(create_app())
    client.post("/api/hint", json={"english": "포기했어요."})
    client.post("/api/hint", json={"english": "I gave up."})

    assert _prompt(calls[0]).startswith("【语言说明：本课学习语言是韩语】")
    assert "本课学习语言是韩语" not in _prompt(calls[1])


def test_korean_text_uses_korean_tts_voice():
    from webapp.services import natural_tts

    assert natural_tts._voice_for("안녕하세요", natural_tts.DEFAULT_VOICE) == natural_tts.KOREAN_VOICE
    assert natural_tts._voice_for("hello", natural_tts.DEFAULT_VOICE) == natural_tts.DEFAULT_VOICE
    assert natural_tts._voice_for("안녕하세요", "custom-voice") == "custom-voice"


def test_lesson_recommendations_accept_korean_words():
    from webapp.fastapi_routes.v2_lessons import _validate_lesson_recs

    sentences = [{"key": 0, "text": "다이어트들 뭐 에바야 한국말 진짜다."}]
    result = _validate_lesson_recs(
        {"words": [{"word": "에바야", "reason": "网络流行语"}, {"word": "없는말", "reason": "x"}],
         "patterns": [{"sentence_key": 0, "phrase": "한국말 진짜다", "reason": "感叹"}]},
        sentences,
    )

    assert [w["word"] for w in result["words"]] == ["에바야"]
    assert result["patterns"][0]["phrase"] == "한국말 진짜다"
