#!/usr/bin/env python3
"""spofdownloader — Spotify metadata -> YouTube audio -> tagged local file.

Pipeline:
    1. SpotifyScraper   : scrapes track/album/playlist metadata from Spotify's
                          public embed pages (open.spotify.com/embed/...) —
                          no API key, no login, no spotipy.
    2. MusicBrainzClient: fills the fields embed pages don't expose (album
                          name, track number) from the free, keyless
                          MusicBrainz API, correlated by title+artist+duration.
    3. YouTubeResolver  : searches YouTube via yt-dlp, correlates by title
                          and duration, picks the highest-bitrate audio stream.
    4. Transcoder       : remuxes losslessly with ffmpeg (-c:a copy) whenever
                          the codec fits the target container; never performs
                          a silent lossy-to-lossy transcode.
    5. Tagger           : embeds title/artist/album/year/track number and
                          cover art with mutagen (MP4 atoms, FLAC pictures,
                          or Vorbis comments depending on container).

Required pip packages:
    pip install yt-dlp mutagen requests

System dependency: ffmpeg must be on PATH.

No credentials or API keys required.

Usage:
    python spofdownloader.py <spotify-track/album/playlist-url> \
        [-o OUTPUT_DIR] [-f m4a|opus|flac] [-w WORKERS] [--no-enrich] [-v]
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

import requests
import yt_dlp
from yt_dlp.utils import DownloadError
from mutagen.flac import FLAC, Picture
from mutagen.mp4 import MP4, MP4Cover
from mutagen.oggopus import OggOpus
from mutagen.oggvorbis import OggVorbis

logger = logging.getLogger("spofdownloader")

# Which target containers can hold which source codecs without re-encoding.
COPY_COMPATIBLE = {
    "m4a": {"aac", "alac"},
    "opus": {"opus"},
    "ogg": {"vorbis"},
}
# Native container to fall back to when a lossless copy into the requested
# container is impossible (keeps quality instead of degrading it).
NATIVE_CONTAINER = {"opus": "opus", "vorbis": "ogg", "aac": "m4a", "alac": "m4a"}

MAX_DURATION_DRIFT_S = 15  # search result must be within this many seconds

# YouTube rate-limiting mitigation: pause between yt-dlp requests and, when a
# download is rejected anyway (HTTP 403), fall back to the next-best match.
YTDLP_SLEEP_INTERVAL_S = 1
YTDLP_MAX_SLEEP_INTERVAL_S = 5
MAX_DOWNLOAD_CANDIDATES = 3

SPOTIFY_EMBED_URL = "https://open.spotify.com/embed/{kind}/{sid}"
# Embed pages are served fully rendered to browser user agents; the plain
# track/album pages are JS shells that would need a real headless browser.
HTTP_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64; rv:130.0) Gecko/20100101 Firefox/130.0"
)

MUSICBRAINZ_API = "https://musicbrainz.org/ws/2/recording/"
# MusicBrainz policy: identify yourself and stay under 1 request/second.
MUSICBRAINZ_USER_AGENT = "spofdownloader/0.2 (personal music tagging tool)"
MUSICBRAINZ_MIN_INTERVAL_S = 1.1
MAX_MB_DURATION_DRIFT_MS = 10_000


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass
class TrackMetadata:
    """Structured, in-memory representation of one Spotify track."""

    title: str
    artists: list[str] = field(default_factory=list)
    album: str = ""
    release_year: str = ""
    track_number: int = 0
    duration_ms: int = 0
    cover_url: Optional[str] = None
    spotify_id: str = ""

    @property
    def artist_str(self) -> str:
        return ", ".join(self.artists)

    @property
    def search_query(self) -> str:
        return f"{self.title} {self.artist_str} audio"

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# Helpers (pure functions, unit-tested)
# --------------------------------------------------------------------------

def parse_spotify_url(url: str) -> tuple[str, str]:
    """Return (resource_type, spotify_id) from an open.spotify.com URL or URI.

    Raises ValueError for anything that is not a track/album/playlist.
    """
    m = re.search(
        r"(?:open\.spotify\.com/(?:intl-[a-z]{2}(?:-[A-Z]{2})?/)?|spotify:)"
        r"(track|album|playlist)[/:]([A-Za-z0-9]+)",
        url,
    )
    if not m:
        raise ValueError(f"Unrecognized Spotify URL: {url!r}")
    return m.group(1), m.group(2)


def sanitize_filename(name: str, max_len: int = 180) -> str:
    """Make a string safe to use as a filename on common filesystems."""
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name).strip(" .")
    return cleaned[:max_len] or "untitled"


def score_search_entry(entry: dict, track: TrackMetadata) -> float:
    """Rank one yt-dlp search entry against the Spotify track.

    Higher is better. Entries whose duration drifts more than
    MAX_DURATION_DRIFT_S from Spotify's are heavily penalized.
    """
    score = 0.0
    title = (entry.get("title") or "").casefold()

    duration = entry.get("duration")
    if duration and track.duration_ms:
        drift = abs(duration - track.duration_ms / 1000)
        score -= drift if drift <= MAX_DURATION_DRIFT_S else 1000 + drift

    if track.title.casefold() in title:
        score += 20
    if any(a.casefold() in title for a in track.artists):
        score += 10
    if any(word in title for word in ("audio", "official", "lyric")):
        score += 3
    if any(word in title for word in ("live", "cover", "remix", "reaction")):
        # Penalize unless the Spotify title itself contains the word.
        if not any(w in track.title.casefold() for w in ("live", "remix", "cover")):
            score -= 25
    return score


def rank_entries(entries: list[dict], track: TrackMetadata) -> list[dict]:
    """Return the non-empty entries sorted best-match-first."""
    candidates = [e for e in entries if e]
    return sorted(candidates, key=lambda e: score_search_entry(e, track), reverse=True)


def pick_best_entry(entries: list[dict], track: TrackMetadata) -> Optional[dict]:
    ranked = rank_entries(entries, track)
    return ranked[0] if ranked else None


def extract_embed_entity(html: str) -> dict:
    """Pull the server-rendered entity JSON out of a Spotify embed page."""
    m = re.search(
        r'<script id="__NEXT_DATA__" type="application/json"[^>]*>(.*?)</script>',
        html,
        re.S,
    )
    if not m:
        raise ValueError("no __NEXT_DATA__ payload (page layout changed or bot-blocked)")
    try:
        return json.loads(m.group(1))["props"]["pageProps"]["state"]["data"]["entity"]
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"unexpected embed JSON structure: {exc}") from exc


def largest_image_url(images: list[dict]) -> Optional[str]:
    valid = [i for i in images or [] if i.get("url")]
    if not valid:
        return None
    return max(valid, key=lambda i: i.get("maxWidth") or i.get("width") or 0)["url"]


def track_from_embed_entity(entity: dict) -> TrackMetadata:
    """Convert a track embed entity into TrackMetadata.

    Embed pages carry no album name; MusicBrainzClient fills that later.
    """
    artists = [a["name"] for a in entity.get("artists", []) if a.get("name")]
    if not artists and entity.get("subtitle"):
        artists = [entity["subtitle"]]
    release = (entity.get("releaseDate") or {}).get("isoString") or ""
    images = (entity.get("visualIdentity") or {}).get("image") or []
    return TrackMetadata(
        title=entity.get("title") or entity.get("name") or "",
        artists=artists,
        release_year=release[:4],
        duration_ms=entity.get("duration") or 0,
        cover_url=largest_image_url(images),
        spotify_id=entity.get("id") or "",
    )


def lucene_escape(text: str) -> str:
    """Escape Lucene query syntax for MusicBrainz search terms."""
    return re.sub(r'([+\-!(){}\[\]^"~*?:\\/]|&&|\|\|)', r"\\\1", text)


def strip_version_descriptor(title: str) -> str:
    """Drop Spotify's ' - Remastered 2011'-style suffix for MB queries.

    Spotify appends version descriptors after ' - '; MusicBrainz recording
    titles don't carry them, so an exact-phrase search would find nothing.
    """
    return title.split(" - ")[0].strip() or title


def pick_musicbrainz_release(recordings: list[dict], track: TrackMetadata) -> dict:
    """Choose album/year/track-number info from MusicBrainz search results.

    Recordings whose length is far from Spotify's duration are rejected
    (same-named live/edit/megamix versions abound); bootlegs are dropped.
    Among the remaining releases: the artist's own releases beat Various
    Artists compilations, official studio albums beat singles, which beat
    compilations/live sets (secondary-typed release groups), official
    releases beat promos, and the earliest date breaks ties.
    """
    best: Optional[tuple] = None
    for rec in recordings or []:
        length = rec.get("length")
        if (
            length and track.duration_ms
            and abs(length - track.duration_ms) > MAX_MB_DURATION_DRIFT_MS
        ):
            continue
        for release in rec.get("releases") or []:
            status = (release.get("status") or "").lower()
            if status == "bootleg":
                continue
            group = release.get("release-group") or {}
            primary = (group.get("primary-type") or "").lower()
            secondary = group.get("secondary-types") or []
            date = release.get("date") or "9999"
            if primary == "album" and not secondary:
                type_rank = 0
            elif primary == "single" and not secondary:
                type_rank = 1
            elif not secondary:
                type_rank = 2
            else:
                type_rank = 3
            credit = (release.get("artist-credit") or [{}])[0].get("name") or ""
            # Prefer full-precision dates: well-curated studio albums carry
            # exact YYYY-MM-DD dates, mislabeled compilations rarely do.
            rank = (
                1 if credit == "Various Artists" else 0,
                type_rank,
                0 if status == "official" else 1,
                0 if len(date) == 10 else 1,
                date,
            )
            if best is None or rank < best[0]:
                media = (release.get("media") or [{}])[0]
                number = str(((media.get("track") or [{}])[0]).get("number") or "")
                best = (rank, {
                    "album": release.get("title") or "",
                    "year": date[:4] if date[:4].isdigit() else "",
                    "track_number": int(number) if number.isdigit() else 0,
                })
    return best[1] if best else {}


# --------------------------------------------------------------------------
# 1. Spotify metadata extraction (keyless embed-page scraping)
# --------------------------------------------------------------------------

class SpotifyScraper:
    """Scrapes track metadata from Spotify's public embed pages.

    open.spotify.com/embed/{track,album,playlist}/{id} pages are served
    fully rendered with a __NEXT_DATA__ JSON blob — no API key, no login.
    """

    def __init__(self, enricher: Optional["MusicBrainzClient"] = None) -> None:
        self.session = requests.Session()
        self.session.headers["User-Agent"] = HTTP_USER_AGENT
        self.enricher = enricher

    def fetch(self, url: str) -> list[TrackMetadata]:
        resource_type, spotify_id = parse_spotify_url(url)
        if resource_type == "track":
            tracks = [track_from_embed_entity(self._entity("track", spotify_id))]
        elif resource_type == "album":
            tracks = self._album(spotify_id)
        else:
            tracks = self._playlist(spotify_id)
        if self.enricher:
            for track in tracks:
                if not track.album or not track.track_number:
                    self.enricher.enrich(track)
        return tracks

    def _entity(self, kind: str, spotify_id: str) -> dict:
        url = SPOTIFY_EMBED_URL.format(kind=kind, sid=spotify_id)
        try:
            resp = self.session.get(url, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"Spotify embed fetch failed for {url}: {exc}") from exc
        try:
            return extract_embed_entity(resp.text)
        except ValueError as exc:
            raise RuntimeError(f"{url}: {exc}") from exc

    def _album(self, album_id: str) -> list[TrackMetadata]:
        entity = self._entity("album", album_id)
        album_name = entity.get("name") or ""
        cover = largest_image_url((entity.get("visualIdentity") or {}).get("image") or [])
        items = entity.get("trackList") or []
        # Album embeds omit the release date, but every track embed carries
        # it, so borrow it from the first track.
        year = ""
        if items:
            first_id = (items[0].get("uri") or "").rpartition(":")[2]
            if first_id:
                try:
                    release = self._entity("track", first_id).get("releaseDate") or {}
                    year = (release.get("isoString") or "")[:4]
                except RuntimeError as exc:
                    logger.warning("Could not resolve album release year: %s", exc)
        tracks = []
        for number, item in enumerate(items, start=1):
            tracks.append(TrackMetadata(
                title=item.get("title") or "",
                artists=[item.get("subtitle") or ""],
                album=album_name,
                release_year=year,
                track_number=number,
                duration_ms=item.get("duration") or 0,
                cover_url=cover,
                spotify_id=(item.get("uri") or "").rpartition(":")[2],
            ))
        return tracks

    def _playlist(self, playlist_id: str) -> list[TrackMetadata]:
        entity = self._entity("playlist", playlist_id)
        ids = [
            (item.get("uri") or "").rpartition(":")[2]
            for item in entity.get("trackList") or []
        ]
        ids = [sid for sid in ids if sid]
        # Playlist rows only carry title/artist; per-track embed pages add
        # release year, duration, and per-album cover art.
        tracks: list[TrackMetadata] = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for sid, track in zip(ids, pool.map(self._track_or_none, ids)):
                if track:
                    tracks.append(track)
                else:
                    logger.warning("Skipping unresolvable playlist track %s", sid)
        return tracks

    def _track_or_none(self, spotify_id: str) -> Optional[TrackMetadata]:
        try:
            return track_from_embed_entity(self._entity("track", spotify_id))
        except RuntimeError as exc:
            logger.warning("%s", exc)
            return None


# --------------------------------------------------------------------------
# 2. MusicBrainz enrichment (keyless)
# --------------------------------------------------------------------------

class MusicBrainzClient:
    """Fills album/track-number/year gaps via the free MusicBrainz API.

    Spotify embed pages don't expose album names for bare tracks, so we
    search MusicBrainz by title+artist and correlate by duration. Requests
    are serialized behind a lock to respect the 1 req/s policy.
    """

    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.headers["User-Agent"] = MUSICBRAINZ_USER_AGENT
        self._lock = threading.Lock()
        self._last_request = 0.0

    def enrich(self, track: TrackMetadata) -> None:
        for query in self._candidate_queries(track):
            try:
                recordings = self._request(query)
            except (requests.RequestException, ValueError) as exc:
                logger.warning("MusicBrainz lookup failed for %r: %s", track.title, exc)
                return
            info = pick_musicbrainz_release(recordings, track)
            if info:
                track.album = track.album or info["album"]
                track.track_number = track.track_number or info["track_number"]
                track.release_year = track.release_year or info["year"]
                return
        logger.debug("No MusicBrainz match for %r", track.title)

    def _candidate_queries(self, track: TrackMetadata) -> list[str]:
        """Strictest-first query tiers, each relaxing the previous one.

        Popular songs appear on hundreds of compilations, each a separate MB
        recording that floods a plain search, so tier 1 excludes recordings
        with any secondary-typed (compilation/live/DJ-mix) release. That is
        too aggressive when the canonical recording itself also sits on a
        compilation, so tier 2 keeps the duration+album+official pin only,
        and tier 3 is the bare title+artist search.
        """
        base = f'recording:"{lucene_escape(strip_version_descriptor(track.title))}"'
        if track.artists:
            base += f' AND artist:"{lucene_escape(track.artists[0])}"'
        queries = [base]
        if track.duration_ms:
            pinned = (
                f"{base} AND dur:[{track.duration_ms - MAX_MB_DURATION_DRIFT_MS}"
                f" TO {track.duration_ms + MAX_MB_DURATION_DRIFT_MS}]"
                " AND primarytype:album AND status:official"
            )
            queries.insert(0, pinned)
            queries.insert(0, f"{pinned} AND -secondarytype:*")
        return queries

    def _request(self, query: str) -> list[dict]:
        with self._lock:
            wait = MUSICBRAINZ_MIN_INTERVAL_S - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            try:
                # limit=50: popular songs appear on so many compilations
                # (each its own MB recording) that the canonical studio
                # recording often sits well past the first few results.
                resp = self.session.get(
                    MUSICBRAINZ_API,
                    params={"query": query, "fmt": "json", "limit": "50"},
                    timeout=30,
                )
            finally:
                self._last_request = time.monotonic()
        resp.raise_for_status()
        return resp.json().get("recordings") or []


# --------------------------------------------------------------------------
# 3 + 4. YouTube search, download, lossless transcode
# --------------------------------------------------------------------------

class YouTubeResolver:
    """Finds and downloads the best matching audio stream via yt-dlp."""

    def __init__(self, target_format: str) -> None:
        self.target_format = target_format
        if target_format == "m4a":
            # Prefer an AAC stream so the final remux is a pure -c:a copy.
            self.format_selector = "bestaudio[ext=m4a]/bestaudio/best"
        else:
            # Opus (itag 251, ~160 kbps) is YouTube's best audio stream.
            self.format_selector = "bestaudio[acodec=opus]/bestaudio/best"

    def search(self, track: TrackMetadata) -> list[dict]:
        """Return YouTube candidates ranked best-match-first."""
        opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "extract_flat": True,
            "noplaylist": True,
        }
        # yt-dlp ships no type stubs, so Pyright infers `params: None` from
        # the untyped default and rejects any dict.
        with yt_dlp.YoutubeDL(opts) as ydl:  # type: ignore[arg-type]
            result = ydl.extract_info(f"ytsearch5:{track.search_query}", download=False)
        # A flat ytsearch always yields a plain list of dicts; the PagedList
        # in yt-dlp's inferred union never occurs here.
        candidates = rank_entries(result.get("entries") or [], track)  # type: ignore[arg-type]
        if not candidates:
            raise RuntimeError(f"No YouTube results for {track.search_query!r}")
        logger.debug("Matched %r -> %s", track.title,
                     candidates[0].get("url") or candidates[0].get("id"))
        return candidates

    def download_with_fallback(self, candidates: list[dict], workdir: Path) -> tuple[Path, str]:
        """Try ranked candidates in order until one downloads.

        YouTube intermittently rejects individual videos with HTTP 403
        (rate-limiting / expired tokens); the next-best match usually works,
        so one rejected video must not fail the whole track.
        """
        attempts = candidates[:MAX_DOWNLOAD_CANDIDATES]
        last_exc: Optional[Exception] = None
        for i, entry in enumerate(attempts, start=1):
            try:
                return self.download(entry, workdir)
            except DownloadError as exc:
                last_exc = exc
                if i < len(attempts):
                    logger.warning(
                        "Download %d/%d failed (%s); trying next-best match.",
                        i, len(attempts), exc,
                    )
                    for leftover in workdir.iterdir():  # drop partial files
                        leftover.unlink(missing_ok=True)
        raise RuntimeError(
            f"All {len(attempts)} candidate download(s) failed"
        ) from last_exc

    def download(self, entry: dict, workdir: Path) -> tuple[Path, str]:
        """Download the audio stream; return (file path, source codec)."""
        opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "format": self.format_selector,
            "outtmpl": str(workdir / "source.%(ext)s"),
            # Randomized pause before each download; softens 403 rate-limiting.
            "sleep_interval": YTDLP_SLEEP_INTERVAL_S,
            "max_sleep_interval": YTDLP_MAX_SLEEP_INTERVAL_S,
        }
        url = entry.get("url") or f"https://www.youtube.com/watch?v={entry['id']}"
        # yt-dlp ships no type stubs; see the note in search().
        with yt_dlp.YoutubeDL(opts) as ydl:  # type: ignore[arg-type]
            info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info))
        codec = (info.get("acodec") or "").split(".")[0]  # "mp4a.40.2" -> "mp4a"
        if codec.startswith("mp4a"):
            codec = "aac"
        logger.debug(
            "Downloaded %s (codec=%s, abr=%s kbps, format_id=%s)",
            path.name, codec, info.get("abr"), info.get("format_id"),
        )
        return path, codec


class Transcoder:
    """Wraps ffmpeg. Copies streams losslessly whenever possible."""

    def __init__(self, target_format: str) -> None:
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg not found on PATH — install it first.")
        self.target_format = target_format

    def transcode(self, source: Path, dest_stem: Path, codec: str) -> Path:
        """Produce the final audio file next to dest_stem; return its path."""
        target = self.target_format
        if target == "flac":
            # Lossy -> lossless: no additional quality loss, allowed.
            args, dest = ["-c:a", "flac"], dest_stem.with_suffix(".flac")
        elif codec in COPY_COMPATIBLE.get(target, set()):
            args, dest = ["-c:a", "copy"], dest_stem.with_suffix(f".{target}")
        else:
            # Requested container can't hold this codec. Re-encoding would be
            # lossy-to-lossy, so keep the stream untouched in its native
            # container instead.
            native = NATIVE_CONTAINER.get(codec)
            if not native:
                raise RuntimeError(f"Unsupported source codec {codec!r} for {source.name}")
            logger.warning(
                "No %s stream available for %s; keeping original %s stream "
                "in .%s to avoid lossy re-encode.",
                target, dest_stem.name, codec, native,
            )
            args, dest = ["-c:a", "copy"], dest_stem.with_suffix(f".{native}")

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source), "-vn", *args, str(dest),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed for {source.name}: {result.stderr.strip()}")
        return dest


# --------------------------------------------------------------------------
# 5. Tagging & cover embedding
# --------------------------------------------------------------------------

class Tagger:
    """Embeds Spotify metadata and cover art into the final file."""

    def tag(self, path: Path, track: TrackMetadata) -> None:
        cover_data, cover_mime = self._fetch_cover(track.cover_url)
        suffix = path.suffix.lower()
        if suffix == ".m4a":
            self._tag_mp4(path, track, cover_data, cover_mime)
        elif suffix == ".flac":
            self._tag_flac(path, track, cover_data, cover_mime)
        elif suffix in (".opus", ".ogg"):
            self._tag_ogg(path, track, cover_data, cover_mime)
        else:
            raise RuntimeError(f"Don't know how to tag {suffix} files.")

    @staticmethod
    def _fetch_cover(url: Optional[str]) -> tuple[Optional[bytes], str]:
        if not url:
            return None, ""
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("Cover art download failed (%s); tagging without art.", exc)
            return None, ""
        data = resp.content
        mime = "image/png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
        return data, mime

    @staticmethod
    def _tag_mp4(path: Path, track: TrackMetadata, cover: Optional[bytes], mime: str) -> None:
        audio = MP4(str(path))
        audio["\xa9nam"] = [track.title]
        audio["\xa9ART"] = [track.artist_str]
        audio["\xa9alb"] = [track.album]
        if track.release_year:
            audio["\xa9day"] = [track.release_year]
        if track.track_number:
            audio["trkn"] = [(track.track_number, 0)]
        if cover:
            fmt = MP4Cover.FORMAT_PNG if mime == "image/png" else MP4Cover.FORMAT_JPEG
            audio["covr"] = [MP4Cover(cover, imageformat=fmt)]
        audio.save()

    @classmethod
    def _tag_flac(cls, path: Path, track: TrackMetadata, cover: Optional[bytes], mime: str) -> None:
        audio = FLAC(str(path))
        cls._set_vorbis_comments(audio, track)
        if cover:
            audio.clear_pictures()
            audio.add_picture(cls._build_picture(cover, mime))
        audio.save()

    @classmethod
    def _tag_ogg(cls, path: Path, track: TrackMetadata, cover: Optional[bytes], mime: str) -> None:
        audio = OggOpus(str(path)) if path.suffix.lower() == ".opus" else OggVorbis(str(path))
        cls._set_vorbis_comments(audio, track)
        if cover:
            encoded = base64.b64encode(cls._build_picture(cover, mime).write())
            audio["metadata_block_picture"] = [encoded.decode("ascii")]
        audio.save()

    @staticmethod
    def _set_vorbis_comments(audio, track: TrackMetadata) -> None:
        audio["title"] = [track.title]
        audio["artist"] = track.artists or [""]
        audio["album"] = [track.album]
        if track.release_year:
            audio["date"] = [track.release_year]
        if track.track_number:
            audio["tracknumber"] = [str(track.track_number)]

    @staticmethod
    def _build_picture(data: bytes, mime: str) -> Picture:
        pic = Picture()
        pic.type = 3  # front cover
        pic.mime = mime
        pic.data = data
        return pic


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

class DownloadPipeline:
    """Ties the stages together and processes tracks concurrently."""

    def __init__(self, output_dir: Path, target_format: str, workers: int) -> None:
        self.output_dir = output_dir
        self.workers = workers
        self.resolver = YouTubeResolver(target_format)
        self.transcoder = Transcoder(target_format)
        self.tagger = Tagger()
        self.target_format = target_format
        output_dir.mkdir(parents=True, exist_ok=True)

    def run(self, tracks: list[TrackMetadata]) -> tuple[list[Path], list[str]]:
        done: list[Path] = []
        failed: list[str] = []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(self._process, t): t for t in tracks}
            for future in as_completed(futures):
                track = futures[future]
                label = f"{track.artist_str} - {track.title}"
                try:
                    result = future.result()
                    if result:
                        done.append(result)
                        logger.info("Done: %s", result.name)
                    else:
                        logger.info("Skipped (already exists): %s", label)
                except Exception as exc:
                    failed.append(label)
                    logger.error("Failed: %s — %s", label, exc)
        return done, failed

    def _process(self, track: TrackMetadata) -> Optional[Path]:
        stem = self.output_dir / sanitize_filename(f"{track.artist_str} - {track.title}")
        for ext in (self.target_format, "opus", "ogg", "m4a"):
            if stem.with_suffix(f".{ext}").exists():
                return None

        logger.info("Processing: %s", stem.name)
        candidates = self.resolver.search(track)
        workdir = Path(tempfile.mkdtemp(prefix="spof-"))
        try:
            source, codec = self.resolver.download_with_fallback(candidates, workdir)
            final = self.transcoder.transcode(source, stem, codec)
            try:
                self.tagger.tag(final, track)
            except Exception:
                final.unlink(missing_ok=True)  # don't leave half-tagged files
                raise
            return final
        finally:
            shutil.rmtree(workdir, ignore_errors=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download Spotify tracks/albums/playlists as tagged audio via YouTube."
    )
    parser.add_argument("url", help="Spotify track/album/playlist URL or URI")
    parser.add_argument("-o", "--output", type=Path, default=Path("downloads"),
                        help="output directory (default: ./downloads)")
    parser.add_argument("-f", "--format", choices=("m4a", "opus", "flac"), default="opus",
                        help="target container (default: opus — lossless copy of "
                             "YouTube's best stream)")
    parser.add_argument("-w", "--workers", type=int, default=2,
                        help="concurrent downloads for playlists/albums "
                             "(default: 2 — higher values invite YouTube 403s)")
    parser.add_argument("--no-enrich", action="store_true",
                        help="skip MusicBrainz album/track-number enrichment "
                             "(faster: MusicBrainz allows only 1 request/second)")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    enricher = None if args.no_enrich else MusicBrainzClient()
    try:
        tracks = SpotifyScraper(enricher=enricher).fetch(args.url)
    except (RuntimeError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    if not tracks:
        logger.error("No playable tracks found at that URL.")
        return 2
    logger.info("Fetched metadata for %d track(s).", len(tracks))

    try:
        pipeline = DownloadPipeline(args.output, args.format, max(1, args.workers))
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 2

    done, failed = pipeline.run(tracks)
    logger.info("Finished: %d succeeded, %d failed, %d skipped.",
                len(done), len(failed), len(tracks) - len(done) - len(failed))
    if failed:
        logger.warning("Failed tracks:\n  %s", "\n  ".join(failed))
    return 1 if failed and not done else 0


if __name__ == "__main__":
    sys.exit(main())
