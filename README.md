# SDVX SFX Renderer

Render SOUND VOLTEX sound effects over chart audio from a VOX chart.

## Features

- Parse most sections of `.vox` chart files
- Render FX/VOL/AUTOTAB sound effects
- Render click sounds for buttons optionally

## Usage

Use Python 3.10 or newer and make sure `ffmpeg` is available on your `PATH`.
From a checkout, create a virtual environment and install the project in editable mode:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Render a chart:

```powershell
sdvx-sfx-renderer sample\chart.vox sample\audio.s3v -o output\render.wav
```

Add click sounds at every BT/FX note start, including holds:

```powershell
sdvx-sfx-renderer sample\chart.vox sample\audio.s3v -o output\render.wav --note-hit
```

Use `sdvx-sfx-renderer --help` to see the available options. `python -m sfx_renderer`
remains available after installation.

### PitchShift Backend

PitchShift uses `librosa` by default. Install the optional backend with
`python -m pip install -e ".[rubberband]"`. It also requires the Rubber Band command-line utility on `PATH` (or
at `RUBBERBAND_EXECUTABLE`). Select it with
`$env:SDVX_PITCH_SHIFT_BACKEND = "rubberband"` before rendering.

## Development

The importable packages are in `src/vox_parser` and `src/sfx_renderer`. After
the editable install, run the tests with `python -m unittest discover -s tests`.
To build a wheel and source distribution, install `build` with
`python -m pip install build`, then run `python -m build`.

## Credits

- [IDA Pro](https://hex-rays.com/ida-pro)
- [silverhawke249/pyKSH-exporter](https://github.com/silverhawke249/pyKSH-exporter)
- [kshootmania/ksm-v2](https://github.com/kshootmania/ksm-v2)
- [kshootmania/ksmaudio](https://github.com/kshootmania/ksmaudio)
- [iDestyKK/2dx_extract](https://github.com/iDestyKK/2dx_extract)
