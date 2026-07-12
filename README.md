# spofdownloader

Download Spotify tracks, albums, and playlists as properly tagged local audio
files, sourced from YouTube. **No API keys, no credentials, no login.**

## How it works

1. **SpotifyScraper** — scrapes track/album/playlist metadata from Spotify's
   public embed pages (`open.spotify.com/embed/...`). Plain HTTP, no browser.
2. **MusicBrainzClient** — fills in what embed pages don't expose (album name,
   track number) from the free MusicBrainz API, correlated by
   title + artist + duration.
3. **YouTubeResolver** — searches YouTube via yt-dlp and ranks results by
   duration drift, title/artist match, and live/cover/remix penalties.
4. **Transcoder** — remuxes losslessly with ffmpeg (`-c:a copy`) whenever the
   codec fits the target container; **never** re-encodes lossy-to-lossy.
5. **Tagger** — embeds title/artist/album/year/track number and cover art with
   mutagen (MP4 atoms, FLAC pictures, or Vorbis comments per container).

## Installation

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`ffmpeg` must be on your PATH (system package manager).

## Usage

```sh
python spofdownloader.py <spotify-url> [options]

# Examples
python spofdownloader.py https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT
python spofdownloader.py https://open.spotify.com/album/5iWtrhvwOCWnHN14rqub04 -f flac
python spofdownloader.py spotify:playlist:37i9dQZF1DXcBWIGoYBM5M -o ~/Music -w 1
```

| Option | Default | Description |
| --- | --- | --- |
| `-o`, `--output DIR` | `./downloads` | Output directory |
| `-f`, `--format` | `opus` | Target container: `opus`, `m4a`, or `flac` |
| `-w`, `--workers N` | `2` | Concurrent downloads (higher values invite YouTube 403s) |
| `--no-enrich` | off | Skip MusicBrainz enrichment (faster; MusicBrainz allows 1 req/s) |
| `-v`, `--verbose` | off | Debug logging |

The default `opus` format is a bit-exact copy of YouTube's best audio stream
(itag 251, ~130–160 kbps Opus). `flac` re-encodes lossy→lossless (no further
quality loss, but no gain either). If the requested container can't hold the
downloaded codec, the file is kept in its native container instead of being
degraded.

## Troubleshooting

### `HTTP Error 403: Forbidden` on downloads

YouTube intermittently rejects download requests when it suspects automation —
especially several parallel downloads from the same IP. Mitigations already
built in:

- Each worker sleeps a randomized 1–5 s before every download
  (`sleep_interval` / `max_sleep_interval`).
- The default worker count is 2; use `-w 1` if you still see 403s.
- When a download is rejected anyway, the tool automatically falls back to the
  next-best YouTube match (up to 3 candidates) before marking a track failed.

If 403s persist for *every* video, your yt-dlp is likely outdated — YouTube
cipher/token changes are usually patched within days:

```sh
.venv/bin/pip install -U yt-dlp
```

Failed tracks are listed at the end of a run; re-running the same command is
safe — already-downloaded files are skipped.

### Wrong album / track number in tags

MusicBrainz enrichment picks the artist's earliest official album, but data
quality varies for obscure tracks. Use `--no-enrich` to tag with Spotify embed
data only (no album name / track number).

## Known limitations

- Playlist embed pages may cap the track list around 100 entries.
- Scraping depends on Spotify's embed page structure; a layout change breaks
  extraction (it fails with a clear error, not silently).

## Development

```sh
.venv/bin/python -m unittest discover -s tests
```

Unit tests cover the deterministic logic (URL parsing, embed JSON extraction,
result ranking, MusicBrainz release picking, download fallback). The
network-bound stages (Spotify, YouTube, ffmpeg) are exercised manually.
