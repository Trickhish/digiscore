# digiScore

A modern, high-accuracy singing score digitizer that transforms PDF sheet music (both native vector PDFs and scanned/raster sheets) into standard MusicXML 4.0 (`.musicxml` or `.mxl`) files.

## Features

- **Dual-Engine Architecture**:
  - **Native Vector Pipeline**: Mathematical glyph & geometry extraction for vector PDFs (MuseScore, Sibelius, Finale, LilyPond, Dorico). Preserves 100% notehead, clef, pitch, duration, and multi-verse lyric precision.
  - **NoteLite / Audiveris OMR Batch Engine**: Integrated headless optical music recognition for scanned, historical, or raster scores with Tesseract OCR support.
- **Multi-Verse Choral Lyrics**: Precise horizontal alignment of syllables to noteheads with support for multi-line verses and divisi/SATB systems.
- **Key & Time Signatures**: Automatic detection of clefs (Treble, Bass, Tenor, clef-octave), accidentals, key alterations, and time signatures.
- **AI Enhancement**: Seamless metadata extraction (title, composer, lyricist, arranger, tempo, parts) and lyrics verification via `ai.dury.dev`.
- **Compliant MusicXML 4.0 & MXL**: Full compatibility with MuseScore, Dorico, Finale, and Sibelius.

## Installation

```bash
git clone <repo-url>
cd digiScore
pip install -e .
```

### Scanned scores: the OMR engine (downloaded for you)
Scanned scores need the Audiveris OMR engine, Tesseract models that include the
legacy engine, and Java 17 or later (not downloaded). digiScore fetches the first
two on first use into `vendor/` (a source checkout) or `~/.cache/digiscore`
(`DIGISCORE_HOME` overrides; `DIGISCORE_NO_DOWNLOAD=1` turns downloading off):

```bash
digiscore --setup          # fetch everything now, check Java
```
- Audiveris 5.11 (about 80 MB) is downloaded for Linux x86_64. Elsewhere install
  Audiveris or NoteLite yourself and set `NOTELITE_BIN=/path/to/bin/NoteLite`.
- The models (`eng`, `fra`, `osd`, from tesseract-ocr/tessdata 4.1.0, about 50 MB)
  matter: the `tessdata` of Linux distributions are LSTM only, and Audiveris then
  finds no text and no lyrics. `TESSDATA_PREFIX` overrides.
- The downloads are git-ignored.

## CLI Usage

### Convert a Vector Score
```bash
digiscore path/to/score.pdf -o output.musicxml
```

### Generate Compressed `.mxl` Format
```bash
digiscore path/to/score.pdf -o output.mxl
```

### Convert a Scanned Score (Using NoteLite OMR)
```bash
digiscore path/to/scanned_score.pdf -o output.musicxml --sheets 1
```
Before recognition, pages are cleaned up as needed: low-resolution scans and
reduced pages (small staves) are upscaled and binarised; photographed pages
(grey, unevenly lit paper) have their lighting evened out and their bowed staff
lines straightened. A page the engine cannot transcribe is left out with a
warning instead of failing the whole score. After recognition, chord names
(Sib, rém, LA4...) and stray page text read as lyrics are removed.

`examples/scanned` holds real scans without reference transcriptions, for
checking by eye: a 1949 Schirmer octavo (Handel, SATB + piano), a photocopied
hymnal page with chord names, a phone photo of a psalm, and a 13-page divisi
score at 150 DPI.

### Choir Mode (drop the accompaniment)
```bash
digiscore path/to/score.pdf -o output.musicxml --choir
```
Keeps the sung parts only (SATB on four staves, SA/TB on two, or any other
voicing) and leaves out organ, piano, strings, continuo and other instruments.
A part is taken as sung when its staff label names a voice, or, unlabelled,
when it carries lyrics. Scores without any sung part (piano pieces) are left
whole. Two-voice staves stay as one part with two voices, unless split:

```bash
digiscore score.pdf -o output.musicxml --choir --split-voices
```
`--split-voices` writes one part per voice: a staff shared by two voices
(labelled "S A", "T/B"..., or unlabelled with two voices in most bars) becomes
two parts, named from the label (Soprano/Alto, Tenor/Bass). Stem-up notes go to
the upper part and stem-down notes to the lower one; a chord gives its top and
bottom notes, a single note is a unison for both, and words printed once for the
staff are copied to the lower part where it has none of its own. Staves named for one voice keep their divisi.

Tenor parts written on a plain treble clef are sung an octave lower, as the
convention has it: a part labelled Tenor (or the third of four) on a treble clef
with pitches well above a tenor's reach is written with the clef "treble, 8 below"
and its notes an octave down, so playback puts it where it is sung (vector scores
and scans alike).

Notes without a stem need care on a shared staff, since the stem is what says
which voice a note is in:
- a whole note beside stemmed notes of another pitch is a second voice, and goes
  to the voice that still has room for it in the bar (not by its height);
- heads a second apart are drawn side by side, so a long note (a dotted half, or
  two half notes) set sideways against another is still two voices;
- two stemless heads of one pitch side by side are one unison;
- a rest in the middle of a bar of beamed notes that already fill it is the other
  voice's rest;
- scores that mix shared SA/TB staves with passages of four staves (or open with
  three staves) are read as one set of parts: a voice written on a shared staff
  here and on a staff of its own there comes out as one part.
`examples/failed_scores/` holds scores that used to fail this way; their bars
are checked in `tests/test_accuracy.py` (no bar over-full, no part copied into
another where the page shows two voices).
On the ten SA/TB CPDL scores, the worst voice of each matches the reference
voice to 94% on average (`python tools/bench_split.py`). Scanned scores are
split the same way on the OMR's MusicXML, keeping its ties, beams and
barlines; there the result follows the recognition (about 0.9 per voice on
clean 130 DPI scans of these scores, less where the OMR itself struggles).

### Engine Selection & Options
- `--engine {auto,vector,notelite}`: Choose specific engine or let digiScore auto-detect (default: `auto`).
- `--no-ai`: Disable AI metadata extraction and lyric reading (see below).
- `--sheets SHEETS`: Specify sheet numbers/ranges for OMR (e.g. `1` or `1-3`).
- `--choir`: Choir mode, sung parts only (see above).
- `--split-voices`: One part per voice for staves shared by two voices.
- `-v, --verbose`: Display verbose progress output.

### Result checks

Every conversion ends with checks that need no reference score
(`digiscore/validate.py`). The CLI prints a one-line summary when something is
off; `--report` lists every finding:

```bash
digiscore score.pdf -o out.musicxml --report
```
- **errors:** a bar holding more music than its time signature (when the same
  excess repeats bar after bar, the time signature itself is flagged as probably
  misread), parts with different bar counts;
- **warnings:** a voice copied into another, an empty part, notes far outside the
  voice's range (an octave or clef error), many bars shorter than the signature;
- **notes:** a few short bars (pickups, volta endings), tied notes that go
  nowhere, a sung part without lyrics while the others have them.

In Python: `digiscore.pipeline.last_report` after `convert_score(...)`, or
`digiscore.validate.check(path_or_xml)`. On the synthetic set it finds nothing; on
real scans it points at what to look at, where there is no reference to compare to.

## Python API

```python
from digiscore import convert_score, is_vector_score

# Check if score is vector or raster
if is_vector_score("score.pdf"):
    print("Vector PDF detected")

# Convert score to MusicXML
output_path = convert_score(
    input_path="score.pdf",
    output_path="score.musicxml",
    engine="auto",
    use_ai=True,
    choir=False,  # True: sung parts only
    split_voices=False,  # True: SA / TB staves become one part per voice
)
```

## Running Tests

```bash
pytest -v tests/
```

## Synthetic ground truth

`examples/synthetic/` holds generated scores (various meters including cut and
common time, 1-4 voices, multiple verses, ties, repeats, key and time changes)
with the MusicXML that MuseScore 4 rendered them from:

```bash
python tools/make_synthetic.py --count 20          # needs MuseScore 4 (MSCORE=path) and xvfb-run
python tools/bench_synthetic.py                    # vector path
python tools/bench_synthetic.py --scan 130 --engine notelite   # same scores as 130 DPI fake scans
python tools/bench_synthetic.py --dir examples/cpdl          # real choral scores from CPDL
python tools/bench_synthetic.py --dir examples/cpdl --choir  # the same in choir mode
python tools/bench_synthetic.py --dir examples/musetrainer   # piano scores
```

Current results (mean share of notes right per score, worst part; repeats =
repeat signs and volta endings found / expected, matched by position):

| Set | Scores | Notes | Lyrics | Repeats |
|---|---|---|---|---|
| `examples/synthetic` (vector) | 20 | 1.000 (20 perfect) | 1.000 | 12/12 |
| `examples/source_and_pdf` | 3 | 1.000 | 1.000 | – |
| `examples/cpdl` | 41 | 0.900 (10 perfect) | 0.904 | 26/42 |
| `examples/cpdl --choir` | 41 | 0.909 (11 perfect) | 0.904 | 26/42 |
| `examples/musetrainer` | 12 | 0.954 (7 perfect) | – | 17/17 |
| `examples/synthetic --scan 130` (Audiveris 5.11, with AI) | 20 | 0.956 | 0.833 (`lyrics_all`) | 12/12 |
| 8 CPDL choir scores as 130 DPI scans (Audiveris 5.11, with AI) | 8 | 0.777 | 0.718 (`lyrics_all`) | 3/6 |
| `examples/failed_scores --split-voices` | 8 | no bar over-full except one (Jesus child, bar 23) | – | – |

The scan rows use the open-source Audiveris 5.11 that digiScore downloads. With
NoteLite (a commercial build of the same engine) the same runs gave notes 0.954
and 0.768 and lyrics 0.895 and 0.753: notes are alike, lyrics are a few points
lower with Audiveris.

Several CPDL references add repeat signs that are not printed on the page, so
the repeats score undercounts. `lyrics_all` weighs all parts by syllable count.

### AI lyric reading (scans)

On by default; `--no-ai` / `use_ai=False` turns it off. Needs
`DURY_AI_API_KEY` in the environment or a `.env` file. For every lyric line the
OCR reads, a vision model re-reads the line image with the OCR guess: it splits
syllables the OCR ran together and fixes letters and accents, while the OCR's
own syllable boundaries are kept. The result is placed on the OCR's positions
and aligned to the notes. Without the key the OCR reading is used as is
(lyrics 0.72 vs 0.76 on the CPDL scans, 0.82 vs 0.89 on the synthetic scans).

Vector PDFs from MuseScore 2–4, Sibelius, Finale, LilyPond, capella, Mozart
and several printer drivers (renamed or Type3 music fonts) are read.
