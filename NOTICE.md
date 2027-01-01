# Notices and provenance

This pack is a standalone extraction of the **AudioInfo** node from
[ComfyUI_RyanOnTheInside](https://github.com/ryanontheinside/ComfyUI_RyanOnTheInside)
by RyanOnTheInside, used under the MIT License (see `LICENSE`).

Adapted source files:

- `comfyui_ryanonyheinside/nodes/audio/audio_nodes_utility.py` — `AudioInfo`
  class, its key profiles, key detection, and audio info calculations, carried
  into `simpleaudioinfo/audio_info.py`.
- `comfyui_ryanonyheinside/nodes/audio/librosa_replacements.py` — the
  NumPy/SciPy functions needed for tempo estimation and key detection
  (`beat_track`, `onset_strength`, `_mel_spectrogram`, `_mel_filterbank`,
  `_hz_to_mel`, `_mel_to_hz`, `stft`, `_get_window`, `midi_to_hz`,
  `estimate_tuning`, `piptrack`, `cqt`, `hpss`, `_softmask`,
  `feature_chroma_for_key_detection`), carried into
  `simpleaudioinfo/audio_analysis.py`.
- Option descriptions and tooltips are based on the AudioInfo tooltip entries
  in `tooltips/categories/audio.py`.

Changes for this standalone pack:

- Removed all other RyanOnTheInside nodes and their dependencies (OpenCV,
  pygame, pymunk, openunmix, mido, scikit-image, matplotlib, torchaudio, etc.).
- Removed the RyanOnTheInside base classes, metaclass, and tooltip-registration
  framework; tooltips and a node description are supplied directly by the
  standalone node.
- `detected_bpm` and `beats_per_second` are returned as plain Python floats
  instead of a 0-d NumPy array/NumPy scalar; all values are otherwise computed
  the same way with the same outputs in the same order and with the same types
  (the final `detected_key` output keeps the original `COMBO` type).
- Added input/tensor validation with clear error messages.
- Registers under the unique node type `SimpleAudioInfo` (display name
  `Simple Audio Info`) so it can be installed alongside the RyanOnTheInside
  pack without shadowing or colliding with that pack's `AudioInfo` node type.

The MIT license text is retained verbatim in `LICENSE`
(Copyright (c) 2024 RyanOnTheInside).
