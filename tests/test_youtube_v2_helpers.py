import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from pathlib import Path
from sources.youtube import extract_video_id, source_bundle_to_segment_dicts
from schemas import Segment, SourceBundle
from webapp.services import v2_lessons
from webapp.services.media_reading import build_media_reading_blocks


def test_extract_video_id_supports_common_youtube_urls():
    assert extract_video_id("https://www.youtube.com/watch?v=abc123def45") == "abc123def45"
    assert extract_video_id("https://youtu.be/abc123def45") == "abc123def45"
    assert extract_video_id("abc123def45") == "abc123def45"


def test_source_bundle_to_segment_dicts():
    bundle = SourceBundle(
        source_type="youtube",
        title="Demo",
        source_value="https://www.youtube.com/watch?v=abc123def45",
        youtube_id="abc123def45",
        segments=[Segment(index=1, start=1.0, end=2.5, text="Hello world.")],
    )
    result = source_bundle_to_segment_dicts(bundle)
    assert result == [{"index": 1, "start": 1.0, "end": 2.5, "text": "Hello world."}]


def test_store_media_segments_persists_subtitles_and_reading_projection(monkeypatch):
    segments = [
        {"index": 0, "start": 0.0, "end": 2.0, "text": "First sentence."},
        {"index": 1, "start": 2.2, "end": 4.0, "text": "Second sentence."},
    ]
    stored_subtitles = []
    stored_reading = []
    monkeypatch.setattr(
        v2_lessons.db,
        "replace_v2_subtitle_segments",
        lambda lesson_id, values: stored_subtitles.append((lesson_id, values)),
    )
    monkeypatch.setattr(
        v2_lessons.db,
        "replace_v2_reading_blocks",
        lambda lesson_id, values: stored_reading.append((lesson_id, values)),
    )

    v2_lessons._store_media_segments(42, segments)

    assert stored_subtitles == [(42, segments)]
    assert stored_reading == [(42, build_media_reading_blocks(segments))]


def test_detect_video_language_prefers_metadata_then_orig_track():
    from sources.youtube import _detect_video_language

    assert _detect_video_language({"language": "ko"}) == "ko"
    assert _detect_video_language({"language": "en-US"}) == "en"
    assert _detect_video_language({"automatic_captions": {"en-ko": [], "ko-orig": []}}) == "ko"
    # 暂不支持的语言沿用英语
    assert _detect_video_language({"language": "ja"}) == "en"
    assert _detect_video_language({}) == "en"


def test_pick_subtitle_track_never_uses_machine_translated_captions():
    from sources.youtube import _pick_subtitle_track

    korean_video = {
        "subtitles": {"en": [], "zh-Hans": []},
        "automatic_captions": {"ko-orig": [], "ko": [], "en-ko": [], "en": []},
    }
    assert _pick_subtitle_track(korean_video, "ko") == ("ko-orig", True)
    assert _pick_subtitle_track({"subtitles": {"ko": []}}, "ko") == ("ko", False)
    assert _pick_subtitle_track({"automatic_captions": {"ko-en": []}}, "ko") is None
    assert _pick_subtitle_track({"subtitles": {"en-US": []}}, "en") == ("en-US", False)


def test_korean_youtube_import_records_language_and_skips_english_whisper(monkeypatch):
    bundle = SourceBundle(
        source_type="youtube",
        title="한국어 영상",
        source_value="https://www.youtube.com/watch?v=abc123def45",
        youtube_id="abc123def45",
        segments=[Segment(index=1, start=0.0, end=1.0, text="안녕하세요 여러분")],
        language="ko",
    )
    metadata = {}
    monkeypatch.setattr(v2_lessons, "fetch_youtube_subtitles", lambda url: bundle)
    monkeypatch.setattr(v2_lessons, "_store_media_segments", lambda *a: None)
    monkeypatch.setattr(v2_lessons, "_enqueue_media_alignment", lambda *a: None)
    monkeypatch.setattr(v2_lessons.db, "update_v2_lesson_metadata",
                        lambda lesson_id, **kw: metadata.update(kw))
    monkeypatch.setattr(v2_lessons.db, "set_v2_lesson_status", lambda *a, **kw: None)

    def fail_transcribe(url):
        raise AssertionError("whisper fallback must not run for Korean lessons")

    monkeypatch.setattr(v2_lessons, "_transcribe_youtube_segments", fail_transcribe)

    v2_lessons._fetch_and_store_subtitles(7, bundle.source_value)

    assert metadata == {"title": "한국어 영상", "language": "ko"}


def test_transcript_api_session_has_default_timeout(monkeypatch):
    from requests import Session
    from sources import youtube

    seen = {}

    def fake_request(self, method, url, **kwargs):
        seen.update(kwargs)
        return "response"

    monkeypatch.setattr(Session, "request", fake_request)
    session = youtube._timeout_session()

    assert session.request("GET", "https://example.invalid") == "response"
    assert seen["timeout"] == youtube._TRANSCRIPT_API_TIMEOUT
    session.request("GET", "https://example.invalid", timeout=3)
    assert seen["timeout"] == 3


def test_rate_limited_youtube_reports_retry_hint(monkeypatch):
    import pytest
    from sources import youtube

    def ytdlp(*args, **kwargs):
        raise RuntimeError("ERROR: Unable to download video subtitles: HTTP Error 429: Too Many Requests")

    def transcript_api(*args, **kwargs):
        raise RuntimeError("Too Many Requests")

    monkeypatch.setattr(youtube, "_build_with_ytdlp", ytdlp)
    monkeypatch.setattr(youtube, "_build_with_transcript_api", transcript_api)
    monkeypatch.setattr(youtube, "_default_cookies_file", lambda: None)

    with pytest.raises(RuntimeError, match="429"):
        youtube.build_youtube_lesson("https://www.youtube.com/watch?v=abc123def45")


def test_youtube_embed_allowed_reads_oembed_status(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    monkeypatch.undo()  # 撤销 conftest 对嵌入检查的替换，测真实函数
    from sources import youtube

    def opener_for(outcome):
        class _Opener:
            def open(self, request, timeout=None):
                if isinstance(outcome, int):
                    raise urllib.error.HTTPError(request.full_url, outcome, "x", {}, io.BytesIO(b""))
                if isinstance(outcome, Exception):
                    raise outcome
                response = io.BytesIO(b"{}")
                response.status = 200
                return response
        return lambda *handlers: _Opener()

    for outcome, expected in ((None, True), (401, False), (404, None), (TimeoutError("slow"), None)):
        monkeypatch.setattr(urllib.request, "build_opener", opener_for(outcome))
        assert youtube.youtube_embed_allowed("abc123def45") is expected
    assert youtube.youtube_embed_allowed("") is None
