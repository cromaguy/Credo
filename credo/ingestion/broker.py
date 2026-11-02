"""Level 0: Multimodal Ingestion Broker."""

import hashlib
import logging
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlparse, urlunparse

from credo.schemas import IngestionResult, PlatformSource
from credo.utils.ffmpeg import ensure_ffmpeg_in_path, find_ffmpeg

from .content_lake import ContentLake

logger = logging.getLogger(__name__)


class IngestionBroker:
    """Orchestrates metadata fetching and media byte extraction across social platforms."""

    def __init__(self, content_lake: ContentLake | None = None):
        self.content_lake = content_lake or ContentLake()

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
        local_video_path = video_dir / "raw_video.mp4"

        local_src = Path(url_or_path)
        if local_src.exists() and local_src.is_file():
            import shutil
            from credo.utils.ffmpeg import probe_media_metadata

            target_ext = local_src.suffix or ".mp4"
            dest_video_path = video_dir / f"raw_video{target_ext}"
            if local_src.resolve() != dest_video_path.resolve():
                shutil.copy2(local_src, dest_video_path)

            probed = probe_media_metadata(str(dest_video_path))
            actual_duration = probed.get("duration") or 30.0
            actual_fps = probed.get("fps") or 30.0
            resolution = probed.get("resolution")
            bitrate_kbps = probed.get("bitrate_kbps") or 1200.0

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

            ffmpeg_bin = find_ffmpeg()

            info_opts: dict[str, Any] = {
                "quiet": True,
                "no_warnings": True,
                "ignoreerrors": True,
            }
            if ffmpeg_bin:
                info_opts["ffmpeg_location"] = ffmpeg_bin

            info: dict[str, Any] = {}
            with yt_dlp.YoutubeDL(info_opts) as ydl:
                extracted = ydl.extract_info(url_or_path, download=False)
                if isinstance(extracted, dict):
                    info = extracted

            title = info.get("title") or "Social Media Video"
            desc = info.get("description") or ""
            actual_duration = float(info.get("duration", 0.0) or 0.0)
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
                "format": "bestvideo[height<=480]+bestaudio/best[height<=480]/best",
                "merge_output_format": "mp4",
                "overwrites": True,
                "quiet": True,
                "no_warnings": True,
                "ignoreerrors": True,
                "writesubtitles": False,
                "writeautomaticsub": False,
            }
            if ffmpeg_bin:
                download_opts["ffmpeg_location"] = ffmpeg_bin

            with yt_dlp.YoutubeDL(download_opts) as ydl:
                ydl.download([url_or_path])

            video_candidates = [
                f
                for f in video_dir.glob("raw_video.*")
                if f.suffix.lower() in valid_exts and f.stat().st_size > 1024
            ]
            if video_candidates:
                resolved_video_path = video_candidates[0]
                self.content_lake.save_metadata(video_id, meta)
                return IngestionResult(
                    video_id=video_id,
                    source_url=url_or_path,
                    platform=platform,
                    local_video_path=str(resolved_video_path),
                    title=title,
                    description=desc,
                    duration_seconds=actual_duration or 30.0,
                    fps=fps_val,
                    upload_timestamp=str(info.get("upload_date") or ""),
                    uploader=str(info.get("uploader") or ""),
                    raw_metadata=meta,
                )
        except Exception as e:
            logger.warning(f"Remote extraction failed for {url_or_path}: {e}")

        if not local_video_path.exists():
            local_video_path.touch()

        meta = {
            "source_url": url_or_path,
            "platform": platform.value,
            "is_offline_fallback": True,
        }
        self.content_lake.save_metadata(video_id, meta)

        return IngestionResult(
            video_id=video_id,
            source_url=url_or_path,
            platform=platform,
            local_video_path=str(local_video_path),
            title=None,
            description="",
            duration_seconds=30.0,
            fps=30.0,
            bitrate_kbps=1200.0,
            raw_metadata=meta,
        )
