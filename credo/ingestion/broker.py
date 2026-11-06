"""Level 0: Multimodal Ingestion Broker."""

import hashlib
import logging
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlparse, urlunparse

from credo.config import settings
from credo.errors import PipelineToolError
from credo.schemas import IngestionResult, PlatformSource
from credo.utils.ffmpeg import ensure_ffmpeg_in_path, find_ffmpeg, probe_media_metadata
from credo.utils.tool_health import record_tool_run

from .content_lake import ContentLake
from .youtube_api import fetch_youtube_metadata

logger = logging.getLogger(__name__)

DOWNLOAD_FORMAT = "bestvideo[height<=480]+bestaudio/best[height<=480]/best"


def _estimated_download_bytes(info: dict[str, Any]) -> int:
    """Best-effort size of the streams yt-dlp selected, 0 when unknown.

    For merged video+audio yt-dlp exposes both streams in ``requested_downloads``,
    so their sizes are summed.
    """
    sizes = [
        int(fmt.get("filesize") or fmt.get("filesize_approx") or 0)
        for fmt in (info.get("requested_downloads") or [])
        if isinstance(fmt, dict)
    ]
    total = sum(size for size in sizes if size > 0)
    if total:
        return total
    return int(info.get("filesize") or info.get("filesize_approx") or 0)


class IngestionBroker:
    """Orchestrates metadata fetching and media byte extraction across social platforms."""

    def __init__(self, content_lake: ContentLake | None = None):
        self.content_lake = content_lake or ContentLake()

    @staticmethod
    def _check_duration_limit(duration_seconds: float, context: str) -> None:
        """Rejects remote media longer than the configured ingestion limit.

        A limit of 0 disables the check. Local files are never limited: the cap
        exists to stop downloads, not to refuse media the user already has.
        """
        limit = int(settings.max_video_duration_seconds or 0)
        if limit > 0 and duration_seconds > limit:
            raise PipelineToolError(
                "ingestion",
                f"{context} is {duration_seconds:.0f}s long, above the {limit}s "
                "ingestion limit. Raise MAX_VIDEO_DURATION_SECONDS (or set it to 0 "
                "to disable the limit) to analyze it.",
                stage="level_0_ingestion",
            )

    @staticmethod
    def _check_size_limit(size_bytes: float, context: str) -> None:
        """Rejects downloads larger than the configured size limit (0 disables it)."""
        limit_mb = int(settings.max_download_size_mb or 0)
        if limit_mb <= 0 or size_bytes <= 0:
            return
        limit_bytes = limit_mb * 1024 * 1024
        if size_bytes > limit_bytes:
            raise PipelineToolError(
                "ingestion",
                f"{context} is {size_bytes / (1024 * 1024):.0f} MB, above the "
                f"{limit_mb} MB download limit. Raise MAX_DOWNLOAD_SIZE_MB (or set "
                "it to 0 to disable the limit) to download it.",
                stage="level_0_ingestion",
            )

    def _youtube_enrichment(
        self, url_or_path: str
    ) -> tuple[dict[str, Any], str | None]:
        """Fetches optional Data API provenance, recording rather than raising failures.

        The key is optional and these fields are provenance, not measured media, so a
        quota error must not abort a scan; the reason lands in the lake metadata.
        """
        api_key = (settings.youtube_api_key or "").strip()
        if not api_key:
            return {}, None
        try:
            return fetch_youtube_metadata(url_or_path, api_key), None
        except PipelineToolError as error:
            logger.warning("YouTube Data API enrichment skipped: %s", error)
            return {}, str(error)

    def identify_platform(self, url_or_path: str) -> PlatformSource:
        """Determines platform origin from URL string."""
        if not url_or_path.startswith("http"):
            return PlatformSource.UNKNOWN
        domain = urlparse(url_or_path).netloc.lower()
        if "youtube.com" in domain or "youtu.be" in domain:
            return PlatformSource.YOUTUBE
        elif "instagram.com" in domain:
            return PlatformSource.INSTAGRAM
        elif "tiktok.com" in domain:
            return PlatformSource.TIKTOK
        elif "twitter.com" in domain or "x.com" in domain:
            return PlatformSource.X
        return PlatformSource.UNKNOWN

    def generate_video_id(self, url_or_path: str) -> str:
        """Generates a reproducible unique identifier for the media stream."""
        canonical = url_or_path.strip().replace("\\", "/")
        local_p = Path(url_or_path)
        if local_p.exists():
            canonical = str(local_p.resolve()).replace("\\", "/")
        elif canonical.startswith("http"):
            parsed = urlparse(canonical)
            allowed_params = {"v"}
            filtered_q = [(k, v) for k, v in parse_qsl(parsed.query) if k in allowed_params]
            new_query = "&".join(f"{k}={v}" for k, v in filtered_q)
            canonical = urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", new_query, ""))

        return "vid_" + hashlib.md5(canonical.encode("utf-8")).hexdigest()[:12]

    def ingest(self, url_or_path: str, target_video_id: str | None = None) -> IngestionResult:
        """Ingests video from a URL or local path, writing raw artifacts into the Content Lake.

        ``target_video_id`` pins the lake folder, which lets a re-run reuse the media
        already cached for that audit instead of downloading it again.
        """
        ensure_ffmpeg_in_path()
        video_id = target_video_id or self.generate_video_id(url_or_path)
        platform = self.identify_platform(url_or_path)
        video_dir = self.content_lake.get_video_dir(video_id)

        local_src = Path(url_or_path)
        if not url_or_path.startswith("http") and not (
            local_src.exists() and local_src.is_file()
        ):
            raise PipelineToolError(
                "ingestion",
                f"Local media file not found: {url_or_path}",
                stage="level_0_ingestion",
            )

        if local_src.exists() and local_src.is_file():
            import shutil

            target_ext = local_src.suffix or ".mp4"
            dest_video_path = video_dir / f"raw_video{target_ext}"
            if local_src.resolve() != dest_video_path.resolve():
                shutil.copy2(local_src, dest_video_path)

            probed = probe_media_metadata(str(dest_video_path))
            has_duration = bool(probed.get("duration"))
            record_tool_run(
                "ffprobe",
                has_duration,
                (
                    f"Probed {dest_video_path.name}"
                    if has_duration
                    else "ffprobe returned no duration for the local file"
                ),
            )
            if not has_duration:
                raise PipelineToolError(
                    "ffprobe",
                    f"Could not read a duration from '{local_src.name}'. "
                    "The file may be corrupt or not a media file.",
                    stage="level_0_ingestion",
                )

            actual_duration = float(probed["duration"])
            actual_fps = float(probed.get("fps") or 30.0)
            resolution = probed.get("resolution")
            bitrate_kbps = float(probed.get("bitrate_kbps") or 1200.0)

            meta = {
                "source": "local_file",
                "filename": local_src.name,
                "size_bytes": local_src.stat().st_size,
                "duration": actual_duration,
                "fps": actual_fps,
                "resolution": resolution,
                "bitrate_kbps": bitrate_kbps,
            }
            self.content_lake.save_metadata(video_id, meta)
            return IngestionResult(
                video_id=video_id,
                source_url=str(local_src.absolute()),
                platform=platform,
                local_video_path=str(dest_video_path),
                title=local_src.stem,
                duration_seconds=actual_duration,
                fps=actual_fps,
                bitrate_kbps=bitrate_kbps,
                raw_metadata=meta,
            )

        cached_media = None
        if target_video_id:
            cached_media = next(
                (
                    f
                    for f in sorted(video_dir.glob("raw_video.*"))
                    if f.is_file()
                    and f.suffix.lower() in {".mp4", ".webm", ".mkv", ".mov", ".avi"}
                    and f.stat().st_size > 1024
                ),
                None,
            )

        if cached_media is not None:
            meta = self.content_lake.load_metadata(video_id) or {}
            return IngestionResult(
                video_id=video_id,
                source_url=url_or_path,
                platform=self.identify_platform(str(meta.get("webpage_url") or url_or_path)),
                local_video_path=str(cached_media),
                title=meta.get("title")
                or (None if url_or_path.startswith("http") else Path(url_or_path).stem),
                description=meta.get("description") or "",
                duration_seconds=float(meta.get("duration") or 30.0),
                fps=float(meta.get("fps") or 30.0),
                upload_timestamp=str(meta.get("upload_date") or ""),
                uploader=str(meta.get("uploader") or ""),
                raw_metadata=meta,
            )

        try:
            import yt_dlp
        except Exception as e:
            record_tool_run("ytdlp", False, f"yt-dlp is not installed: {e}")
            raise PipelineToolError(
                "yt-dlp",
                "yt-dlp is not installed, so remote URLs cannot be ingested. "
                "Install it with `pip install yt-dlp`.",
                stage="level_0_ingestion",
            ) from e

        ffmpeg_bin = find_ffmpeg()
        if not ffmpeg_bin:
            record_tool_run("ffmpeg", False, "FFmpeg is not installed")
            raise PipelineToolError(
                "ffmpeg",
                "FFmpeg is required to merge remote streams but was not found. "
                "Install it from Settings -> Tools -> FFmpeg & Media.",
                stage="level_0_ingestion",
            )

        info_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            # Select the same format that will be downloaded so the size
            # estimate checked below describes the actual download.
            "format": DOWNLOAD_FORMAT,
            "ffmpeg_location": ffmpeg_bin,
        }

        try:
            with yt_dlp.YoutubeDL(info_opts) as ydl:
                extracted = ydl.extract_info(url_or_path, download=False)
        except Exception as e:
            record_tool_run("ytdlp", False, f"Metadata extraction failed: {e}")
            raise PipelineToolError(
                "yt-dlp",
                f"Could not read metadata for {url_or_path}: {e}",
                stage="level_0_ingestion",
            ) from e

        if not isinstance(extracted, dict):
            record_tool_run("ytdlp", False, "yt-dlp returned no media metadata")
            raise PipelineToolError(
                "yt-dlp",
                f"yt-dlp returned no media metadata for {url_or_path}. The URL may be "
                "unsupported, private or offline.",
                stage="level_0_ingestion",
            )
        info = extracted

        title = info.get("title") or "Social Media Video"
        desc = info.get("description") or ""
        actual_duration = float(info.get("duration", 0.0) or 0.0)
        if actual_duration > 0:
            self._check_duration_limit(actual_duration, f"'{title}'")
        estimated_bytes = _estimated_download_bytes(info)
        if estimated_bytes > 0:
            self._check_size_limit(estimated_bytes, f"'{title}'")
        youtube_meta, youtube_error = self._youtube_enrichment(url_or_path)
        fps_val = float(info.get("fps", 30.0) or 30.0)

        meta = {
            "title": title,
            "description": desc,
            "uploader": info.get("uploader"),
            "duration": actual_duration,
            "upload_date": info.get("upload_date"),
            "view_count": info.get("view_count"),
            "webpage_url": info.get("webpage_url", url_or_path),
            "subtitles": info.get("subtitles", {}),
            "automatic_captions": info.get("automatic_captions", {}),
        }
        if youtube_meta:
            meta["youtube_api"] = youtube_meta
        if youtube_error:
            meta["youtube_api_error"] = youtube_error

        valid_exts = {".mp4", ".webm", ".mkv", ".mov", ".avi"}
        for stale in video_dir.glob("raw_video.*"):
            if stale.stat().st_size == 0 or stale.suffix.lower() == ".part" or stale.suffix.lower() not in valid_exts:
                try:
                    stale.unlink()
                except Exception:
                    pass

        outtmpl_pattern = str(video_dir / "raw_video.%(ext)s")
        download_opts: dict[str, Any] = {
            "outtmpl": outtmpl_pattern,
            "format": DOWNLOAD_FORMAT,
            "merge_output_format": "mp4",
            "overwrites": True,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "writesubtitles": False,
            "writeautomaticsub": False,
            "ffmpeg_location": ffmpeg_bin,
        }

        try:
            with yt_dlp.YoutubeDL(download_opts) as ydl:
                ydl.download([url_or_path])
        except Exception as e:
            record_tool_run("ytdlp", False, f"Download failed: {e}")
            raise PipelineToolError(
                "yt-dlp",
                f"Download failed for {url_or_path}: {e}",
                stage="level_0_ingestion",
            ) from e

        video_candidates = [
            f
            for f in video_dir.glob("raw_video.*")
            if f.suffix.lower() in valid_exts and f.stat().st_size > 1024
        ]
        if not video_candidates:
            record_tool_run("ytdlp", False, "Download finished without a usable media file")
            raise PipelineToolError(
                "yt-dlp",
                f"Download finished but produced no usable video file for {url_or_path}.",
                stage="level_0_ingestion",
            )

        record_tool_run("ytdlp", True, f"Downloaded {video_candidates[0].name}")
        resolved_video_path = video_candidates[0]

        probed = probe_media_metadata(str(resolved_video_path))
        probed_duration = float(probed.get("duration") or 0.0)
        record_tool_run(
            "ffprobe",
            bool(probed_duration),
            (
                f"Probed {resolved_video_path.name}"
                if probed_duration
                else "ffprobe returned no stream metadata for the download"
            ),
        )
        if probed_duration <= 0:
            raise PipelineToolError(
                "ffprobe",
                f"Downloaded media '{resolved_video_path.name}' has no readable duration.",
                stage="level_0_ingestion",
            )

        try:
            self._check_duration_limit(probed_duration, f"'{resolved_video_path.name}'")
            self._check_size_limit(
                resolved_video_path.stat().st_size, f"'{resolved_video_path.name}'"
            )
        except PipelineToolError:
            # Never keep a rejected download in the content lake.
            try:
                resolved_video_path.unlink()
            except OSError:
                pass
            raise

        actual_duration = probed_duration
        fps_val = float(probed.get("fps") or fps_val)
        meta.update(
            {
                "duration": actual_duration,
                "fps": fps_val,
                "resolution": probed.get("resolution"),
                "bitrate_kbps": probed.get("bitrate_kbps"),
            }
        )
        self.content_lake.save_metadata(video_id, meta)
        return IngestionResult(
            video_id=video_id,
            source_url=url_or_path,
            platform=platform,
            local_video_path=str(resolved_video_path),
            title=title,
            description=desc,
            duration_seconds=actual_duration,
            fps=fps_val,
            resolution=probed.get("resolution"),
            upload_timestamp=str(
                youtube_meta.get("published_at") or info.get("upload_date") or ""
            ),
            uploader=str(info.get("uploader") or ""),
            raw_metadata=meta,
        )
