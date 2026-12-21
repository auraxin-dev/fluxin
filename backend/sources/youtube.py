from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path

from schemas import Segment, SourceBundle
from sources.subtitle_parser import parse_subtitle_file

_BASE_DIR = Path(__file__).resolve().parents[2]  # repo 根目录（backend/sources/ 上两级）


def _yt_proxy() -> str | None:
    """Optional proxy for all YouTube traffic — used on cloud servers whose
    datacenter IP is bot-checked by YouTube. Set YOUTUBE_PROXY, e.g.
    http://mihomo:7890 (compose service name)."""
    import os

    return os.environ.get("YOUTUBE_PROXY", "").strip() or None


# 网络超时：YouTube 限流（429）或连接无响应时尽快失败，让课程显示错误、可以重试，
# 而不是让后台线程无限期挂住、课程一直停在 pending。
_SOCKET_TIMEOUT_SECONDS = 20
_YTDLP_NETWORK_OPTIONS = {
    "socket_timeout": _SOCKET_TIMEOUT_SECONDS,
    "retries": 3,
    "extractor_retries": 2,
}
# youtube-transcript-api 的 requests 调用默认没有超时：(连接, 读取) 秒
_TRANSCRIPT_API_TIMEOUT = (10, 20)


def _timeout_session():
    """requests.Session that applies a default timeout to every request."""
    from requests import Session

    class _TimeoutSession(Session):
        def request(self, method, url, **kwargs):
            kwargs.setdefault("timeout", _TRANSCRIPT_API_TIMEOUT)
            return super().request(method, url, **kwargs)

    return _TimeoutSession()


def _default_cookies_file() -> str | None:
    """Pick up a Netscape cookies.txt placed by the user/deploy, so the web flow
    gets YouTube cookies without a CLI flag. Priority: explicit env var, then
    $ELT_CONFIG_DIR (cloud config volume), then repo resources/."""
    import os

    candidates: list[Path] = []
    env_file = os.environ.get("YOUTUBE_COOKIES_FILE", "").strip()
    if env_file:
        candidates.append(Path(env_file))
    config_dir = os.environ.get("ELT_CONFIG_DIR", "").strip()
    if config_dir:
        candidates.append(Path(config_dir) / "youtube_cookies.txt")
    candidates.append(_BASE_DIR / "resources" / "youtube_cookies.txt")
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def build_youtube_lesson(
    url: str,
    cookies_file: str | None = None,
    download_audio: bool = False,
) -> SourceBundle:
    cookies_file = cookies_file or _default_cookies_file()
    video_id = extract_video_id(url)
    try:
        bundle = _build_with_ytdlp(url, video_id, cookies_file)
    except Exception as first_error:
        try:
            bundle = _build_with_transcript_api(url, video_id)
        except Exception as second_error:
            details = f"{first_error} {second_error}"
            if "429" in details or "Too Many Requests" in details or "RequestBlocked" in type(second_error).__name__:
                raise RuntimeError(
                    "YouTube 暂时限制了请求（HTTP 429），请过几分钟后点击重试。"
                ) from second_error
            if "timed out" in details.lower() or "timeout" in details.lower():
                raise RuntimeError("连接 YouTube 超时，请检查网络后点击重试。") from second_error
            raise RuntimeError(
                "YouTube 字幕获取失败：yt-dlp 和 youtube-transcript-api 都未成功。"
                "如果这是受限视频，请尝试更换公开视频，或传入 --youtube-cookies。"
            ) from second_error

    if download_audio:
        cache_dir = _BASE_DIR / ".cache" / "youtube" / video_id
        audio_path = _download_audio(url, video_id, cache_dir, cookies_file)
        bundle = SourceBundle(
            source_type="local_video",
            title=bundle.title,
            source_value=bundle.source_value,
            segments=bundle.segments,
            youtube_id=bundle.youtube_id,
            local_video=audio_path,
            language=bundle.language,
        )

    return bundle


def _download_audio(url: str, video_id: str, cache_dir: Path, cookies_file: str | None) -> Path:
    """Download audio-only stream via yt-dlp, cache to avoid re-download."""
    from yt_dlp import YoutubeDL

    cache_dir.mkdir(parents=True, exist_ok=True)
    audio_path = cache_dir / f"{video_id}.m4a"
    if audio_path.exists() and audio_path.stat().st_size > 0:
        print(f"  复用已下载音频：{audio_path}", flush=True)
        return audio_path

    print("  下载 YouTube 音频中…", flush=True)
    from sources.media_bins import find_ffmpeg_dir
    opts = {
        "format": "bestaudio[ext=m4a]/bestaudio/best",
        "outtmpl": str(cache_dir / f"{video_id}.%(ext)s"),
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "m4a", "preferredquality": "128"}],
        "quiet": True,
        "no_warnings": True,
        **_YTDLP_NETWORK_OPTIONS,
    }
    _ffmpeg_dir = find_ffmpeg_dir()
    if _ffmpeg_dir:
        opts["ffmpeg_location"] = _ffmpeg_dir
    if cookies_file:
        opts["cookiefile"] = cookies_file
    if proxy := _yt_proxy():
        opts["proxy"] = proxy
    with YoutubeDL(opts) as ydl:
        ydl.download([url])

    if not audio_path.exists():
        candidates = list(cache_dir.glob(f"{video_id}.*"))
        if candidates:
            candidates[0].rename(audio_path)
        else:
            raise RuntimeError("YouTube 音频下载失败，未找到输出文件。")
    return audio_path


def download_youtube_audio(url: str, cookies_file: str | None = None) -> Path:
    """Download or reuse the audio stream for background alignment."""
    video_id = extract_video_id(url)
    cache_dir = _BASE_DIR / ".cache" / "youtube" / video_id
    return _download_audio(url, video_id, cache_dir, cookies_file)


_OEMBED_URL = "https://www.youtube.com/oembed?format=json&url=https://www.youtube.com/watch?v={video_id}"


def youtube_embed_allowed(video_id: str, *, timeout: float = 8.0) -> bool | None:
    """导入前检查视频能否在其他网站嵌入播放（EchoLingo 用 YouTube 嵌入播放器）。

    YouTube oEmbed：200 = 允许嵌入；401 = 上传者禁止嵌入；404 = 视频不存在或私享。
    返回 True / False；网络异常、限流等无法判断时返回 None（调用方放行，不挡导入）。
    注意：少数音乐类视频 oEmbed 显示允许、实际播放仍被拒，只能在播放器报错时发现。
    """
    import urllib.error
    import urllib.request

    if not video_id:
        return None
    handlers = []
    proxy = _yt_proxy()
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    opener = urllib.request.build_opener(*handlers)
    request = urllib.request.Request(
        _OEMBED_URL.format(video_id=video_id), headers={"User-Agent": "Mozilla/5.0"}
    )
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status == 200 or None
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return False
        return None
    except Exception:
        return None


# 课程支持的学习语言：视频原语言在其中就按原语言抓字幕，否则沿用英语。
SUPPORTED_LANGUAGES = ("en", "ko")
DEFAULT_LANGUAGE = "en"


def _base_language(code: str | None) -> str:
    """'ko-orig' / 'en-US' / 'ko_KR' -> 'ko' / 'en' / 'ko'."""
    return re.split(r"[-_]", str(code or "").strip().lower(), maxsplit=1)[0]


def _detect_video_language(info: dict) -> str:
    """视频原语言：优先 yt-dlp 的 language 字段，其次自动字幕里的 '<lang>-orig' 轨。"""
    language = _base_language(info.get("language"))
    if not language:
        for key in (info.get("automatic_captions") or {}):
            if key.endswith("-orig"):
                language = _base_language(key)
                break
    return language if language in SUPPORTED_LANGUAGES else DEFAULT_LANGUAGE


def _pick_subtitle_track(info: dict, language: str) -> tuple[str, bool] | None:
    """返回 (字幕轨 key, 是否自动字幕)。手动字幕优先，其次原语言自动字幕。

    自动字幕只取 '<lang>-orig' 或 '<lang>'；'<lang>-<别的语言>' 是 YouTube 机器翻译，不要。
    """
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    manual_keys = [k for k in manual if _base_language(k) == language and k != "live_chat"]
    if manual_keys:
        exact = [k for k in manual_keys if k.lower() == language]
        return (exact or sorted(manual_keys))[0], False
    for key in (f"{language}-orig", language):
        if key in auto:
            return key, True
    return None


def _build_with_ytdlp(url: str, video_id: str, cookies_file: str | None = None) -> SourceBundle:
    from yt_dlp import YoutubeDL

    cache_dir = _BASE_DIR / ".cache" / "youtube" / video_id
    info_cache = cache_dir / "info.json"
    cached_info: dict = {}
    if info_cache.exists():
        try:
            cached_info = json.loads(info_cache.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached_info = {}
    # 旧缓存没有记录语言/字幕轨（那时一律抓英文），不复用，重新识别一次。
    cached_track = str(cached_info.get("subtitle_track") or "")
    cached_vtt = cache_dir / f"{video_id}.{cached_track}.vtt" if cached_track else None

    base_options = {"skip_download": True, "quiet": True, "no_warnings": True, **_YTDLP_NETWORK_OPTIONS}
    if cookies_file:
        base_options["cookiefile"] = cookies_file
    if proxy := _yt_proxy():
        base_options["proxy"] = proxy

    if cached_vtt and cached_vtt.exists() and cached_info.get("language"):
        print(f"  复用已缓存字幕：{cached_vtt}", flush=True)
        subtitle_path = cached_vtt
        title = cached_info.get("title", video_id)
        language = str(cached_info["language"])
    else:
        with YoutubeDL(base_options) as ydl:
            info = ydl.extract_info(url, download=False)
        language = _detect_video_language(info)
        track = _pick_subtitle_track(info, language)
        if track is None and language != DEFAULT_LANGUAGE:
            print(f"  未找到 {language} 字幕，改用英文字幕", flush=True)
            language = DEFAULT_LANGUAGE
            track = _pick_subtitle_track(info, language)
        if track is None:
            raise RuntimeError("未找到可用字幕（英文/韩文），无法生成精听页面。")
        track_key, is_auto = track
        print(f"  视频语言：{language}，字幕轨：{track_key}{'（自动字幕）' if is_auto else ''}", flush=True)

        with tempfile.TemporaryDirectory(prefix="english-lesson-") as tmpdir:
            tmp_path = Path(tmpdir)
            options = {
                **base_options,
                "writesubtitles": not is_auto,
                "writeautomaticsub": is_auto,
                "subtitleslangs": [track_key],
                "subtitlesformat": "vtt",
                "outtmpl": str(tmp_path / "%(id)s.%(ext)s"),
            }
            with YoutubeDL(options) as ydl:
                ydl.process_ie_result(info, download=True)

            tmp_vtt = tmp_path / f"{info['id']}.{track_key}.vtt"
            if not tmp_vtt.exists():
                tmp_vtt = _find_subtitle(tmp_path, info["id"])
            if not tmp_vtt:
                raise RuntimeError("字幕下载失败，无法生成精听页面。")

            cache_dir.mkdir(parents=True, exist_ok=True)
            subtitle_path = cache_dir / f"{video_id}.{track_key}.vtt"
            shutil.copy(tmp_vtt, subtitle_path)
            title = info.get("title", info["id"])
            info_cache.write_text(
                json.dumps(
                    {"title": title, "id": video_id, "language": language,
                     "subtitle_track": track_key},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

    segments = parse_subtitle_file(subtitle_path, debug_dir=cache_dir)
    if not segments:
        raise RuntimeError("字幕解析失败，未得到可用句子。")

    return SourceBundle(
        source_type="youtube",
        title=title,
        source_value=url,
        segments=segments,
        youtube_id=video_id,
        language=language,
    )


def _build_with_transcript_api(url: str, video_id: str) -> SourceBundle:
    from youtube_transcript_api import YouTubeTranscriptApi

    if proxy := _yt_proxy():
        from youtube_transcript_api.proxies import GenericProxyConfig

        api = YouTubeTranscriptApi(
            proxy_config=GenericProxyConfig(http_url=proxy, https_url=proxy),
            http_client=_timeout_session(),
        )
    else:
        api = YouTubeTranscriptApi(http_client=_timeout_session())
    # 按 YouTube 自动生成轨（= 视频原语言）决定语言；拿不到就沿用英文。
    language = DEFAULT_LANGUAGE
    try:
        for item in api.list(video_id):
            if item.is_generated and _base_language(item.language_code) in SUPPORTED_LANGUAGES:
                language = _base_language(item.language_code)
                break
    except Exception:
        pass
    preferred = ["ko", "ko-KR"] if language == "ko" else ["en", "en-US", "en-GB"]
    transcript = api.fetch(video_id, languages=preferred)
    segments = [
        Segment(
            index=i + 1,
            text=item.text.strip(),
            start=float(item.start),
            end=float(item.start + item.duration),
        )
        for i, item in enumerate(transcript)
        if item.text.strip()
    ]
    merged = _merge_short_segments(segments)
    return SourceBundle(
        source_type="youtube",
        title=f"YouTube Lesson {video_id}",
        source_value=url,
        segments=merged,
        youtube_id=video_id,
        language=language,
    )


def _find_subtitle(tmp_path: Path, video_id: str) -> Path | None:
    candidates = sorted(tmp_path.glob(f"{video_id}*.vtt"))
    for candidate in candidates:
        if ".en" in candidate.name:
            return candidate
    return candidates[0] if candidates else None


def extract_video_id(url: str) -> str:
    patterns = [
        r"v=([A-Za-z0-9_-]{11})",
        r"youtu\.be/([A-Za-z0-9_-]{11})",
        r"embed/([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url):
        return url
    raise ValueError(f"无法从链接中解析 YouTube video id: {url}")


_extract_video_id = extract_video_id  # legacy alias


def source_bundle_to_segment_dicts(bundle: SourceBundle) -> list[dict]:
    return [
        {
            "index": s.index, "start": s.start, "end": s.end, "text": s.text,
            **({"words": s.words} if getattr(s, "words", None) else {}),
        }
        for s in bundle.segments
    ]


def fetch_youtube_subtitles(url: str, cookies_file: str | None = None) -> SourceBundle:
    return build_youtube_lesson(url, cookies_file=cookies_file, download_audio=False)


def _merge_short_segments(items: list[Segment]) -> list[Segment]:
    merged: list[Segment] = []
    bucket: list[Segment] = []
    index = 1
    for segment in items:
        bucket.append(segment)
        combined = " ".join(item.text for item in bucket)
        if re.search(r"[.!?][\"']?$", segment.text) or len(combined.split()) >= 18:
            merged.append(
                Segment(
                    index=index,
                    text=combined,
                    start=bucket[0].start,
                    end=bucket[-1].end,
                )
            )
            bucket = []
            index += 1
    if bucket:
        merged.append(
            Segment(
                index=index,
                text=" ".join(item.text for item in bucket),
                start=bucket[0].start,
                end=bucket[-1].end,
            )
        )
    return merged
