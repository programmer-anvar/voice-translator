from collections import deque

import numpy as np


SAMPLE_RATE = 16000


class SpeechSegmenter:
    """VAD hodisalari asosida ovozni tarjima qilinadigan bo'laklarga ajratadi.

    To'xtovsiz nutq max_seconds ga yetsa, oxirgi qismidagi eng sokin joydan
    kesiladi. Kesilgan joydan keyingi ovoz navbatdagi bo'lakka o'tadi.
    """

    def __init__(self, vad, max_seconds=7.0, min_cut_seconds=4.0,
                 min_seconds=0.35, preroll_frames=10):
        self._vad = vad
        self._max_samples = int(max_seconds * SAMPLE_RATE)
        self._min_cut_samples = int(min_cut_seconds * SAMPLE_RATE)
        self._min_samples = int(min_seconds * SAMPLE_RATE)
        self._preroll = deque(maxlen=preroll_frames)
        self._frames = []
        self._length = 0
        self._active = False

    def feed(self, samples, vad_input):
        """Bitta kadrni qabul qiladi; tayyor bo'lakni yoki None qaytaradi."""
        event = self._vad(vad_input)

        if event and "start" in event:
            self._active = True
            # VAD biroz kechikib ishga tushadi: so'z boshi yo'qolmasin.
            self._frames = list(self._preroll) + [samples.copy()]
            self._length = sum(len(frame) for frame in self._frames)
            self._preroll.clear()
        elif self._active:
            self._frames.append(samples.copy())
            self._length += len(samples)
        else:
            self._preroll.append(samples.copy())

        if event and "end" in event and self._active:
            self._active = False
            frames, length = self._frames, self._length
            self._frames, self._length = [], 0
            if length >= self._min_samples:
                return np.concatenate(frames)
            return None

        if self._active and self._length >= self._max_samples:
            return self._cut()
        return None

    def _cut(self):
        energies = np.array([float(np.mean(f * f)) for f in self._frames])
        # Bitta sokin kadr undosh tovush bo'lishi mumkin, shuning uchun
        # ~160 ms lik oynaning o'rtacha energiyasi solishtiriladi.
        smooth = np.convolve(energies, np.ones(5) / 5, mode="same")
        ends = np.cumsum([len(f) for f in self._frames])
        first = int(np.searchsorted(ends, self._min_cut_samples))
        last = max(first + 1, len(self._frames) - 2)
        cut = first + int(np.argmin(smooth[first:last])) + 1

        segment = np.concatenate(self._frames[:cut])
        self._frames = self._frames[cut:]
        self._length = sum(len(frame) for frame in self._frames)
        return segment
