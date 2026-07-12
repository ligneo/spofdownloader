"""Unit tests for the pure helper functions in spofdownloader.

Network-bound stages (Spotify API, yt-dlp download, ffmpeg) are exercised
manually; these tests cover the deterministic logic.
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yt_dlp

from spofdownloader import (
    TrackMetadata,
    YouTubeResolver,
    extract_embed_entity,
    largest_image_url,
    lucene_escape,
    parse_spotify_url,
    pick_best_entry,
    pick_musicbrainz_release,
    rank_entries,
    sanitize_filename,
    track_from_embed_entity,
)


class ParseSpotifyUrlTest(unittest.TestCase):
    def test_track_url(self):
        kind, sid = parse_spotify_url(
            "https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT?si=abc123"
        )
        self.assertEqual((kind, sid), ("track", "4cOdK2wGLETKBW3PvgPWqT"))

    def test_intl_playlist_url(self):
        kind, sid = parse_spotify_url(
            "https://open.spotify.com/intl-tr/playlist/37i9dQZF1DXcBWIGoYBM5M"
        )
        self.assertEqual((kind, sid), ("playlist", "37i9dQZF1DXcBWIGoYBM5M"))

    def test_spotify_uri(self):
        kind, sid = parse_spotify_url("spotify:album:6dVIqQ8qmQ5GBnJ9shOYGE")
        self.assertEqual((kind, sid), ("album", "6dVIqQ8qmQ5GBnJ9shOYGE"))

    def test_rejects_garbage(self):
        with self.assertRaises(ValueError):
            parse_spotify_url("https://example.com/watch?v=xyz")

    def test_rejects_artist_url(self):
        with self.assertRaises(ValueError):
            parse_spotify_url("https://open.spotify.com/artist/0TnOYISbd1XYRBk9myaseg")


class SanitizeFilenameTest(unittest.TestCase):
    def test_strips_forbidden_chars(self):
        self.assertEqual(
            sanitize_filename('AC/DC - "T.N.T?" <live>'),
            "AC_DC - _T.N.T__ _live_",
        )

    def test_empty_becomes_untitled(self):
        self.assertEqual(sanitize_filename("  ..  "), "untitled")

    def test_truncates_long_names(self):
        self.assertEqual(len(sanitize_filename("x" * 500)), 180)


class PickBestEntryTest(unittest.TestCase):
    def setUp(self):
        self.track = TrackMetadata(
            title="Paranoid", artists=["Black Sabbath"], duration_ms=170_000
        )

    def test_prefers_duration_match(self):
        entries = [
            {"id": "a", "title": "Black Sabbath - Paranoid (Official Audio)", "duration": 171},
            {"id": "b", "title": "Black Sabbath - Paranoid (Full Album)", "duration": 2520},
        ]
        self.assertEqual(pick_best_entry(entries, self.track)["id"], "a")

    def test_penalizes_live_versions(self):
        entries = [
            {"id": "live", "title": "Paranoid (Live 1974)", "duration": 172},
            {"id": "studio", "title": "Black Sabbath - Paranoid Audio", "duration": 169},
        ]
        self.assertEqual(pick_best_entry(entries, self.track)["id"], "studio")

    def test_allows_live_when_track_is_live(self):
        live_track = TrackMetadata(
            title="Paranoid - Live", artists=["Black Sabbath"], duration_ms=180_000
        )
        entries = [{"id": "live", "title": "Paranoid (Live)", "duration": 180}]
        self.assertEqual(pick_best_entry(entries, live_track)["id"], "live")

    def test_empty_entries(self):
        self.assertIsNone(pick_best_entry([], self.track))
        self.assertIsNone(pick_best_entry([None], self.track))


class RankEntriesTest(unittest.TestCase):
    def test_orders_best_first_and_drops_empty(self):
        track = TrackMetadata(
            title="Paranoid", artists=["Black Sabbath"], duration_ms=170_000
        )
        entries = [
            None,
            {"id": "live", "title": "Paranoid (Live 1974)", "duration": 172},
            {"id": "studio", "title": "Black Sabbath - Paranoid (Official Audio)",
             "duration": 171},
            {"id": "album", "title": "Black Sabbath - Paranoid (Full Album)",
             "duration": 2520},
        ]
        ranked = rank_entries(entries, track)
        self.assertEqual([e["id"] for e in ranked], ["studio", "live", "album"])


class DownloadFallbackTest(unittest.TestCase):
    """download_with_fallback must survive a 403 on the top match."""

    class _StubResolver(YouTubeResolver):
        def __init__(self, failures: int):
            super().__init__("opus")
            self.failures = failures
            self.attempted: list[str] = []

        def download(self, entry: dict, workdir: Path) -> tuple[Path, str]:
            self.attempted.append(entry["id"])
            if len(self.attempted) <= self.failures:
                (workdir / "source.webm.part").write_bytes(b"partial")
                raise yt_dlp.utils.DownloadError(
                    "unable to download video data: HTTP Error 403: Forbidden"
                )
            return workdir / "source.webm", "opus"

    CANDIDATES = [{"id": "first"}, {"id": "second"}, {"id": "third"}, {"id": "fourth"}]

    def test_falls_back_to_second_best(self):
        resolver = self._StubResolver(failures=1)
        with tempfile.TemporaryDirectory() as tmp, \
                self.assertLogs("spofdownloader", level="WARNING"):
            workdir = Path(tmp)
            _, codec = resolver.download_with_fallback(self.CANDIDATES, workdir)
            self.assertEqual(codec, "opus")
            self.assertEqual(resolver.attempted, ["first", "second"])
            # Partial files from the failed attempt must have been removed.
            self.assertFalse((workdir / "source.webm.part").exists())

    def test_gives_up_after_max_candidates(self):
        resolver = self._StubResolver(failures=99)
        with tempfile.TemporaryDirectory() as tmp, \
                self.assertLogs("spofdownloader", level="WARNING"):
            with self.assertRaises(RuntimeError):
                resolver.download_with_fallback(self.CANDIDATES, Path(tmp))
        self.assertEqual(resolver.attempted, ["first", "second", "third"])


class ExtractEmbedEntityTest(unittest.TestCase):
    def test_extracts_entity(self):
        html = (
            '<html><script id="__NEXT_DATA__" type="application/json">'
            '{"props":{"pageProps":{"state":{"data":{"entity":{"name":"X"}}}}}}'
            "</script></html>"
        )
        self.assertEqual(extract_embed_entity(html), {"name": "X"})

    def test_missing_payload_raises(self):
        with self.assertRaises(ValueError):
            extract_embed_entity("<html><body>bot check</body></html>")

    def test_unexpected_structure_raises(self):
        html = (
            '<script id="__NEXT_DATA__" type="application/json">'
            '{"props":{}}</script>'
        )
        with self.assertRaises(ValueError):
            extract_embed_entity(html)


class TrackFromEmbedEntityTest(unittest.TestCase):
    # Trimmed from a real embed page (Never Gonna Give You Up).
    ENTITY = {
        "type": "track",
        "name": "Never Gonna Give You Up",
        "id": "4cOdK2wGLETKBW3PvgPWqT",
        "title": "Never Gonna Give You Up",
        "artists": [{"name": "Rick Astley", "uri": "spotify:artist:0gxy"}],
        "releaseDate": {"isoString": "1987-11-12T00:00:00Z"},
        "duration": 213573,
        "visualIdentity": {
            "image": [
                {"url": "https://cdn/300", "maxHeight": 300, "maxWidth": 300},
                {"url": "https://cdn/640", "maxHeight": 640, "maxWidth": 640},
            ]
        },
    }

    def test_full_entity(self):
        track = track_from_embed_entity(self.ENTITY)
        self.assertEqual(track.title, "Never Gonna Give You Up")
        self.assertEqual(track.artists, ["Rick Astley"])
        self.assertEqual(track.release_year, "1987")
        self.assertEqual(track.duration_ms, 213573)
        self.assertEqual(track.cover_url, "https://cdn/640")
        self.assertEqual(track.album, "")  # embeds never carry the album name

    def test_subtitle_fallback_for_artists(self):
        track = track_from_embed_entity({"title": "T", "subtitle": "Some Artist"})
        self.assertEqual(track.artists, ["Some Artist"])

    def test_largest_image_empty(self):
        self.assertIsNone(largest_image_url([]))
        self.assertIsNone(largest_image_url([{"maxWidth": 640}]))  # no url


class PickMusicbrainzReleaseTest(unittest.TestCase):
    def setUp(self):
        self.track = TrackMetadata(
            title="Paranoid", artists=["Black Sabbath"], duration_ms=170_000
        )

    @staticmethod
    def _recording(length, releases):
        return {"length": length, "releases": releases}

    @staticmethod
    def _release(title, primary, secondary=(), date="1970-09-18", number="2",
                 status="Official", credit="Black Sabbath"):
        return {
            "title": title,
            "date": date,
            "status": status,
            "artist-credit": [{"name": credit}],
            "release-group": {
                "primary-type": primary,
                "secondary-types": list(secondary),
            },
            "media": [{"track": [{"number": number}]}],
        }

    def test_prefers_studio_album_over_compilation(self):
        recordings = [self._recording(170_500, [
            self._release("Greatest Hits", "Album", secondary=["Compilation"]),
            self._release("Paranoid", "Album"),
        ])]
        info = pick_musicbrainz_release(recordings, self.track)
        self.assertEqual(info["album"], "Paranoid")
        self.assertEqual(info["year"], "1970")
        self.assertEqual(info["track_number"], 2)

    def test_rejects_duration_mismatch(self):
        recordings = [self._recording(500_000, [self._release("Live Album", "Album")])]
        self.assertEqual(pick_musicbrainz_release(recordings, self.track), {})

    def test_earliest_album_wins(self):
        recordings = [self._recording(169_000, [
            self._release("2009 Remaster", "Album", date="2009-01-01"),
            self._release("Paranoid", "Album", date="1970-09-18"),
        ])]
        self.assertEqual(
            pick_musicbrainz_release(recordings, self.track)["album"], "Paranoid"
        )

    def test_skips_bootlegs_and_prefers_official(self):
        recordings = [self._recording(170_000, [
            self._release("Random Bootleg", "Album", status="Bootleg", date="1969-01-01"),
            self._release("Promo Sampler", "Album", status="Promotion", date="1969-06-01"),
            self._release("Paranoid", "Album", status="Official"),
        ])]
        info = pick_musicbrainz_release(recordings, self.track)
        self.assertEqual(info["album"], "Paranoid")

    def test_own_release_beats_various_artists(self):
        # A VA compilation mislabeled as a plain Album must not beat the
        # artist's own release, even one that is itself a compilation.
        recordings = [self._recording(170_000, [
            self._release("Hits 2Hot to Handle", "Album", credit="Various Artists",
                          date="1969-01-01"),
            self._release("We Sold Our Soul", "Album", secondary=["Compilation"]),
        ])]
        info = pick_musicbrainz_release(recordings, self.track)
        self.assertEqual(info["album"], "We Sold Our Soul")

    def test_full_precision_date_beats_bare_year(self):
        # Mislabeled compilations often carry only a year; the real studio
        # album's exact date should win even when the year sorts later.
        recordings = [self._recording(170_000, [
            self._release("Hits 2Hot to Handle", "Album", date="1970"),
            self._release("Paranoid", "Album", date="1970-09-18"),
        ])]
        self.assertEqual(
            pick_musicbrainz_release(recordings, self.track)["album"], "Paranoid"
        )

    def test_empty_input(self):
        self.assertEqual(pick_musicbrainz_release([], self.track), {})


class StripVersionDescriptorTest(unittest.TestCase):
    def test_strips_remaster_suffix(self):
        from spofdownloader import strip_version_descriptor
        self.assertEqual(
            strip_version_descriptor("Bohemian Rhapsody - Remastered 2011"),
            "Bohemian Rhapsody",
        )
        self.assertEqual(strip_version_descriptor("Paranoid"), "Paranoid")


class LuceneEscapeTest(unittest.TestCase):
    def test_escapes_quotes_and_specials(self):
        self.assertEqual(lucene_escape('What "Is" Love?'), 'What \\"Is\\" Love\\?')

    def test_plain_text_untouched(self):
        self.assertEqual(lucene_escape("Paranoid"), "Paranoid")


if __name__ == "__main__":
    unittest.main()
