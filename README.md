# Tranza

Transcribe song lyrics from audio files, offline, with [whisper.cpp](https://github.com/ggerganov/whisper.cpp).
English and Dutch are first-class; any other Whisper language also works.

**Status:** phase 2 of the [plan](#roadmap). The desktop app and the command-line tool work;
Navidrome / Boozie Archive sources and the Android app are next.

## Desktop app

`Tranza.exe` is a single portable file (Windows 10/11; it uses the built-in WebView2).
Drop songs or folders on the window, or use **Add files**, pick a model, language and
output format, and press **Transcribe**. Lyrics show up next to the list and are saved as
`.txt` / `.lrc`, next to each song or in a folder you choose. Files passed on the command
line, or via *Open with → Tranza*, are queued at start.

Settings are kept in `%APPDATA%\io.github.bewwe01.tranza\settings.json`.

## Command line

```bash
# Transcribe one song; writes "song.txt" next to it
tranza transcribe song.flac

# A whole folder, Dutch, timed .lrc and plain .txt, into ./lyrics
tranza transcribe ~/Music/Album -l nl -f both -o lyrics

# Pick a smaller model on a slow machine
tranza transcribe song.mp3 -m small
```

Formats: mp3, flac, wav, ogg (Vorbis and Opus), opus, m4a/aac, alac, aiff, and more.

### Models

The first run downloads the model (~575 MB for the default `large-v3-turbo`).
`tranza models list` shows all of them; `tranza models download small` fetches one ahead of time.

Models are stored in, in order of preference:

1. `TRANZA_MODELS`, if set
2. a `models` folder next to `tranza.exe`: **portable mode**, carry both on a USB stick
3. `%LOCALAPPDATA%\Tranza\models` (Windows) or `~/.local/share/Tranza/models` (Linux)

### Language

`-l auto` (default) listens to the two loudest 30-second parts of the song, so a long
instrumental intro doesn't confuse it, and prefers English or Dutch unless another
language clearly wins. Use `-l en` or `-l nl` to force one.

## How it works

`crates/core`: decode (Symphonia + libopus) → 16 kHz mono (rubato) → whisper.cpp
(beam search, no cross-window context, a short "song lyrics" prompt) → clean-up (drops
`[Music]`, ♪ and subtitle boilerplate such as "Thanks for watching", caps Whisper's
repetition loops, makes stanza breaks at pauses) → `.txt` / `.lrc`.

## Building

```bash
cargo build --release            # needs a C/C++ compiler and CMake
                                 # (Linux GUI also needs libwebkit2gtk-4.1-dev)
cargo test --workspace
```

CI builds a portable `Tranza.exe` (GUI) and `tranza-cli.exe` (static C runtime) on every push, and attaches it to a
GitHub Release for tags `v*`.

## Roadmap

| Phase | |
|---|---|
| 1 | Core + CLI ✅ |
| 2 | Desktop app (Tauri 2): pick files, model manager, progress, cancel ✅ |
| 3 | Navidrome / Subsonic source: sign in, browse, batch |
| 4 | Boozie Archive source, plus "lyrics already exist" check |
| 5 | Android APK: document picker, foreground service, `small` model |
| 6 | Vocal isolation before Whisper, VAD, polish |
