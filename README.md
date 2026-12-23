# Tranza

Transcribe song lyrics from audio files, offline, with [whisper.cpp](https://github.com/ggerganov/whisper.cpp).
English and Dutch are first-class; any other Whisper language also works.

**Status:** desktop app and command line work, with vocal isolation, mixed Dutch/English
songs and Navidrome. Boozie Archive and the Android app are next (see [roadmap](#roadmap)).

## Download

Windows: [**Tranza-windows-x64.zip**](https://github.com/bewwe01/tranza/releases/download/latest/Tranza-windows-x64.zip)
from the [latest build](https://github.com/bewwe01/tranza/releases/tag/latest). Unzip anywhere
and run `Tranza.exe`.

## Desktop app

`Tranza.exe` is a single portable file (Windows 10/11; it uses the built-in WebView2).
It needs the Microsoft Visual C++ runtime, which almost every PC already has; if Windows
reports `VCRUNTIME140.dll` missing, install the *Visual C++ Redistributable (x64)* from
Microsoft.
Drop songs or folders on the window, or use **Add files**, pick a model, language and
output format, and press **Transcribe**. Lyrics show up next to the list and are saved as
`.txt` / `.lrc`, next to each song or in a folder you choose. Tick **Genius** to also get a
text to paste into Genius ([more](#genius)). Files passed on the command
line, or via *Open with → Tranza*, are queued at start.

### Sync lyrics you already have

Switch **Mode** to **Sync my lyrics** to turn a song plus its plain lyrics into a timed
`.lrc`, without transcribing. Tranza uses, in this order: text you paste or load in the
editor on the right, the lyrics in the song's own tags, or a `.txt` / `.lrc` with the same
name next to it (so it also re-times an `.lrc` whose times are off). Your words are kept as
they are; section labels such as `[Chorus]` are left out. For the best result the text
should match what is sung, including repeated choruses.

### Convert lyrics files for Genius

Switch **Mode** to **Convert** to turn `.lrc` or `.txt` files you already have into texts to
paste into [Genius](#genius), without the songs. Add files or a whole folder and press
**Convert**: `Song.lrc` gives `Song.genius.txt` next to it, or in the folder you choose. Labels
in the file such as `[Verse 1: Name]` or `Refrein:` are kept (with Genius's names for the
parts); without them the parts are worked out from what repeats. If a folder has both an
`.lrc` and a `.txt` of a song, the `.lrc` is used.

### Navidrome

The **Navidrome** tab signs in to a Navidrome server, or any Subsonic-compatible one
(Gonic, Airsonic, Ampache…). Type the address as you would in a browser:
`192.168.1.10:4533`, `https://music.example.com`, or a link copied from the Navidrome web
app. Browse **Artists → Albums → Songs** or **Playlists**, or search, and add single songs
or a whole album with **Add all**. Server songs are downloaded to a temporary file,
transcribed, and the file is removed again. Their lyrics get the name of the song's own
file, in a folder per album inside the folder you chose (or `Documents\Tranza Lyrics`):
`02 - Song.wav` gives `Album\02 - Song.lrc`. Put it next to the song on the server and
Navidrome finds it.

Navidrome normally tells apps a made-up file name. At sign-in Tranza turns on **Report Real
Path** for its own entry under *Settings → Players*; nothing else on the server changes.

The password is never stored. It is sent to the server once, when you sign in to Navidrome,
as its web page does; after that Tranza keeps Subsonic's salted token (`md5(password + salt)`)
and the salt, which the server accepts until you change your password. **Sign out** forgets
them.

Settings are kept in `%APPDATA%\io.github.bewwe01.tranza\settings.json`.

## Command line

```bash
# Transcribe one song; writes "song.txt" next to it
tranza transcribe song.flac

# A whole folder, Dutch, timed .lrc and plain .txt, into ./lyrics
tranza transcribe ~/Music/Album -l nl -f both -o lyrics

# Timed .lrc for your player plus a text for Genius
tranza transcribe song.flac -f lrc --genius

# Time lyrics you already have (tags, song.txt, or --lyrics) into song.lrc
tranza sync song.flac
tranza sync song.flac --lyrics words.txt

# Turn lyrics files into texts for Genius (song.genius.txt)
tranza convert song.lrc
tranza convert ~/Music/Album -o genius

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

For songs that switch between the two, use `-l mixed` (**NL + EN** in the app). Whisper
transcribes a file in one language and bends sound-alike words of the other towards it
("Ik close my eyes"), so mixed mode transcribes the song both ways and keeps, for each
stretch of the song, the version Whisper was more confident about. It takes about twice
the Whisper time (vocal isolation still runs once). `TRANZA_DEBUG_MIXED=1` prints each
choice with both scores.

## Vocal isolation

On by default: before Whisper listens, an MDX-Net model (UVR "Kim Vocal 2", 67 MB,
downloaded on first use) removes the instruments. On the test songs this turned the large
model's output for a heavily produced English track from nonsense into the full chorus, and
filled in the verses it had skipped on a Dutch rap track. It roughly doubles the time per
song. Turn it off with the **Isolate vocals** switch, or `--no-isolate` on the command line.

It runs on ONNX Runtime, linked statically into the exe. For a local build without that
download, use `--no-default-features --features ort-dynamic` and point `ORT_DYLIB_PATH` at
an `onnxruntime` library.

## Genius

With **Also save a text for Genius** ticked (`--genius` on the command line), every song also
gets a `Song.genius.txt`, whatever else you save. It follows Genius's transcription guide:

- `[Intro]`, `[Verse 1]`, `[Chorus]`, `[Bridge]` and `[Outro]` headers, one blank line between
  parts and none inside them, and repeated choruses typed out in full.
- Dutch songs open with `[Songtekst van "Title" ft. Guest]` and use the same English part
  names, as Dutch pages on Genius do.
- Ad-libs as `(Yeah)`, small numbers in words, straight quotes, no commas or full stops at the
  end of a line, and Genius's spellings (`'cause`, `tryna`, `okay`, `I'ma`, ...).

The parts are worked out from which lines come back, so check them before you submit, along
with the words. What Tranza can't know is left to you: who sings which part
(`[Verse 1: Name]`), pre-choruses, and `[?]` for words nobody can make out.

## Line timing (`.lrc`)

Whisper only knows roughly when a line is sung. For `.lrc` output a second, small model
(wav2vec2, 95 MB, downloaded on first use) listens to the isolated vocals and finds where
the letters of each line are actually sung, to about 0.02 s, so `.lrc` output always
isolates the vocals. On an English test song with hand-made timing, 86% of the lines land
within 0.1 s of it (30% before), with a typical error of 0.04 s.

- **Timing** (`--lead MS`) shows every line 0.2 or 0.5 s early, for players without a lead-in.
- Pauses of 4 seconds or more get an empty line, so the last one doesn't stay lit.
- Weak spots: overlapping voices, and lines that were misheard. If a line is wrong, fix the
  text and use **Sync my lyrics** on it.

## Speed, GPU and noise

Each song goes through up to five steps: download (server songs), reading the audio,
removing the music (vocal isolation), Whisper, and for `.lrc` timing the lines (always on
the processor, a small step). The app shows the step, the device it
runs on, its percentage and a time estimate per song, plus overall progress for the batch.

- **GPU.** `Tranza.exe` and `tranza-cli.exe` run Whisper on the graphics card through
  Vulkan (NVIDIA, AMD and Intel drivers all include it), and vocal isolation through
  DirectML. Both fall back to the processor when there's no usable GPU. Turn it off with the
  **GPU** checkbox or `--no-gpu`. `Tranza-cpu.exe` is the same app built without Vulkan, for
  PCs where `Tranza.exe` won't start.
- **CPU usage.** **Full** uses up to 8 cores, **Balanced** half of that, **Quiet** a quarter
  (`--cpu full|balanced|light`, or `--threads N`). Fewer cores is slower but keeps the fans
  down; with a working GPU the processor does little either way.

## How it works

`crates/core`: decode (Symphonia + libopus) → vocal isolation (MDX-Net, ONNX Runtime)
→ 16 kHz mono (rubato) → whisper.cpp
(beam search, no text carried from one 30-second window to the next) → clean-up (drops
`[Music]`, ♪ and subtitle boilerplate such as "Thanks for watching", caps Whisper's
repetition loops, makes stanza breaks at pauses) → for `.lrc`, CTC forced alignment
(wav2vec2) → `.txt` / `.lrc`.

## Building

```bash
cargo build --release            # needs a C/C++ compiler and CMake
                                 # (Linux GUI also needs libwebkit2gtk-4.1-dev)
cargo test --workspace
```

The **Build Windows exe** workflow (`.github/workflows/windows.yml`) builds `Tranza.exe` (GUI)
and `tranza-cli.exe` on every push and keeps them as a workflow artifact. A push to the default
branch, or **Actions → Build Windows exe → Run workflow**, also publishes them as the `latest`
pre-release; a `v*` tag publishes a versioned release. Tests and the Android check run in `ci.yml`.

## Roadmap

| Phase | |
|---|---|
| 1 | Core + CLI ✅ |
| 2 | Desktop app (Tauri 2): pick files, model manager, progress, cancel ✅ |
| 3 | Navidrome / Subsonic source: sign in, browse, search, playlists, batch ✅ |
| 4 | Boozie Archive source, plus "lyrics already exist" check |
| 5 | Android APK: document picker, foreground service, `small` model |
| – | Exact `.lrc` timing, and syncing existing lyrics ✅ |
| 6 | Vocal isolation ✅ and mixed NL/EN songs ✅ (moved ahead), VAD, polish |
