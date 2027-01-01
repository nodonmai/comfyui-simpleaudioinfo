"""Standalone Audio Info node.

Adapted from the ``AudioInfo`` node in ComfyUI_RyanOnTheInside
(Copyright (c) 2024 RyanOnTheInside, MIT License; see LICENSE and NOTICE.md).
The outputs, formulas, defaults and behavior are kept the same; the node no
longer depends on the rest of the RyanOnTheInside pack.
"""

from __future__ import annotations

import numpy as np
import torch

from . import audio_analysis as aa


class SimpleAudioInfo:
    """Analyze audio for animation timing, tempo, levels and musical key."""

    DESCRIPTION = (
        "Analyzes an AUDIO input and reports timing and technical information:\n"
        "total frames at the chosen frame rate, frames per beat/bar/quarter/eighth "
        "(assuming 4/4), duration, BPM (estimate, value and rounded), sample rate, "
        "channels, sample count, max/mean/RMS amplitude, the waveform tensor dtype "
        "as bit_depth, and a detected musical key (e.g. 'C major').\n\n"
        "Perfect for synchronizing animations with music using detected BPM, planning "
        "keyframes on musical timing, inspecting audio properties for processing, and "
        "creating amplitude-based effects. BPM and key detection use the lightweight "
        "NumPy/SciPy analysis routines carried with this pack; no external librosa "
        "installation or model download is needed."
    )

    # Sha'ath (2011) key profiles (used by the KeyFinder app)
    MAJOR_PROFILE = np.array([6.6, 2.0, 3.5, 2.3, 4.6, 4.0, 2.5, 5.2, 2.4, 3.7, 2.3, 3.4])
    MINOR_PROFILE = np.array([6.5, 2.7, 3.5, 5.4, 2.6, 3.5, 2.5, 5.2, 4.0, 2.7, 4.3, 3.2])

    # Note names matching the keyscale format in TextEncodeAceStepAudio1.5
    # Using sharps for detection, which covers all keys
    NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {
                    "tooltip": "Input audio to analyze (ComfyUI AUDIO value: waveform tensor + sample rate).",
                }),
                "frame_rate": ("FLOAT", {
                    "default": 30,
                    "min": 0.1,
                    "max": 120,
                    "step": 0.1,
                    "tooltip": "Target frame rate for animation timing calculations (frames per second).",
                }),
            }
        }

    RETURN_TYPES = (
        "INT", "INT", "INT", "INT", "INT", "FLOAT", "FLOAT", "FLOAT", "INT",
        "INT", "INT", "INT", "FLOAT", "FLOAT", "FLOAT", "STRING", "COMBO",
    )
    RETURN_NAMES = (
        "total_frames", "frames_per_beat", "frames_per_bar", "frames_per_quarter", "frames_per_eighth",
        "audio_duration", "beats_per_second", "detected_bpm", "detected_bpm_rounded",
        "sample_rate", "num_channels", "num_samples",
        "max_amplitude", "mean_amplitude", "rms_amplitude", "bit_depth",
        "detected_key",
    )
    FUNCTION = "get_audio_info"
    CATEGORY = "SimpleAudioInfo"

    def _detect_key(self, audio_mono, sample_rate):
        """Detect musical key using HPSS chroma and Sha'ath key profiles."""
        # Early return for very short or silent audio
        if len(audio_mono) < sample_rate * 0.5 or np.max(np.abs(audio_mono)) < 1e-6:
            return "C major"

        # Get energy-weighted chroma profile (HPSS + tuning-compensated)
        chroma_profile = aa.feature_chroma_for_key_detection(y=audio_mono, sr=sample_rate)

        # L2-normalize the chroma profile
        norm = np.linalg.norm(chroma_profile)
        if norm < 1e-8:
            return "C major"
        chroma_profile = chroma_profile / norm

        best_score = -2.0
        best_key = "C major"

        # Test all 24 keys (12 major + 12 minor)
        for i in range(12):
            # Shift LEFT by i to align profile[0] with key root i
            major_rotated = np.roll(self.MAJOR_PROFILE, -i)
            minor_rotated = np.roll(self.MINOR_PROFILE, -i)

            # L2-normalize
            major_rotated = major_rotated / (np.linalg.norm(major_rotated) + 1e-8)
            minor_rotated = minor_rotated / (np.linalg.norm(minor_rotated) + 1e-8)

            # Cosine similarity (dot product of unit vectors)
            major_score = np.dot(chroma_profile, major_rotated)
            if major_score > best_score:
                best_score = major_score
                best_key = f"{self.NOTE_NAMES[i]} major"

            minor_score = np.dot(chroma_profile, minor_rotated)
            if minor_score > best_score:
                best_score = minor_score
                best_key = f"{self.NOTE_NAMES[i]} minor"

        return best_key

    def get_audio_info(self, audio, frame_rate):
        if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
            raise ValueError("Connect a ComfyUI AUDIO value (a dict with 'waveform' and 'sample_rate').")
        waveform = audio["waveform"]
        sample_rate = audio["sample_rate"]
        if not torch.is_tensor(waveform):
            raise ValueError("AUDIO 'waveform' must be a torch tensor.")
        if waveform.numel() == 0:
            raise ValueError("The connected AUDIO waveform is empty.")

        # Basic audio info (same channel logic as the source node).
        num_channels = waveform.shape[1] if waveform.dim() > 2 else 1
        num_samples = waveform.shape[-1]
        audio_duration = num_samples / sample_rate

        # Total frames at the requested animation frame rate.
        total_frames = int(audio_duration * frame_rate)

        # Detect BPM from the mono mix using the source pack's replacement beat tracker.
        audio_mono = waveform.squeeze(0).mean(axis=0).cpu().numpy()
        tempo, _ = aa.beat_track(y=audio_mono, sr=sample_rate)
        tempo_scalar = float(tempo.item() if hasattr(tempo, "item") else tempo)
        detected_bpm_rounded = int(round(tempo_scalar))
        beats_per_second = tempo_scalar / 60.0

        # Frames per beat and musical divisions (4/4 assumption kept from the source node).
        frames_per_beat = int(frame_rate / beats_per_second)
        frames_per_bar = frames_per_beat * 4
        frames_per_quarter = frames_per_beat
        frames_per_eighth = frames_per_beat // 2

        # Amplitude statistics.
        max_amplitude = float(torch.max(torch.abs(waveform)))
        mean_amplitude = float(torch.mean(torch.abs(waveform)))
        rms_amplitude = float(torch.sqrt(torch.mean(waveform ** 2)))

        # The original node reports the tensor dtype string here (e.g. 'torch.float32').
        bit_depth = str(waveform.dtype)

        # Detect musical key.
        detected_key = self._detect_key(audio_mono, sample_rate)

        return (
            total_frames,
            frames_per_beat,
            frames_per_bar,
            frames_per_quarter,
            frames_per_eighth,
            float(audio_duration),
            float(beats_per_second),
            float(tempo_scalar),  # detected_bpm
            detected_bpm_rounded,
            sample_rate,
            num_channels,
            num_samples,
            max_amplitude,
            mean_amplitude,
            rms_amplitude,
            bit_depth,
            detected_key,
        )
