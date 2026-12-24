import queue
import threading
import time

import numpy as np
import pyaudiowpatch as pa
import torch
import torchaudio.functional as audio_functional
from silero_vad import VADIterator, load_silero_vad
from faster_whisper import WhisperModel
from deep_translator import GoogleTranslator

from offline_translator import OfflineTranslator
from segmenter import SpeechSegmenter


LANGUAGE_CODES = {
    "O'zbekcha": "uz",
    "English": "en",
    "Ruscha": "ru",
}


# Google rad etgandan keyin unga qayta murojaat qilishgacha kutish (soniya).
GOOGLE_RETRY_SECONDS = 600
# Tarjimani kutayotgan bo'laklar chegarasi; to'lsa, eng eskisi tashlanadi.
MAX_PENDING_SEGMENTS = 30
# Shuncha vaqt ma'lumot kelmasa, qurilma jim deb hisoblanadi (soniya).
SILENCE_AFTER_SECONDS = 0.2


class EngineError(Exception):
    pass


class AudioTranslatorEngine:
    def __init__(self, output_queue, status_queue, settings):
        self.output_queue = output_queue
        self.status_queue = status_queue
        self.settings = settings
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self._offline_translator = None
        self._google_retry_at = 0.0

    def set_settings(self, settings):
        with self._lock:
            self.settings = dict(settings)

    def start(self):
        if (
            self._thread
            and self._thread.is_alive()
            and not self._stop_event.is_set()
        ):
            return
        # Har ishga tushirishga alohida event: eski oqim qayta tirilib ketmaydi.
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run, args=(self._stop_event,), daemon=True
        )
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3)

    def _status(self, message, kind="info"):
        self.status_queue.put({"message": message, "kind": kind})

    def _run(self, stop_event):
        vad = None
        vad_model = None
        whisper = None
        stream = None
        audio = None

        try:
            self._status("Ovoz modellari tayyorlanmoqda...")
            vad_model = load_silero_vad(onnx=False)
            vad = VADIterator(
                vad_model,
                threshold=0.5,
                sampling_rate=16000,
                min_silence_duration_ms=500,
                speech_pad_ms=250,
            )

            with self._lock:
                model_size = self.settings.get("model_size", "small")
                model_device = self.settings.get("device", "cpu")
                model_compute = self.settings.get("compute_type", "int8")
            whisper = WhisperModel(
                model_size,
                device=model_device,
                compute_type=model_compute,
            )
            if stop_event.is_set():
                return
            self._status("Nutqni matnga aylantirish tayyor")

            audio = pa.PyAudio()
            loopback_index = self._find_loopback(audio)
            device = audio.get_device_info_by_index(loopback_index)
            if not device.get("isLoopbackDevice"):
                raise EngineError("Tanlangan qurilma WASAPI loopback emas.")

            device_rate = int(device["defaultSampleRate"])
            channels = min(max(int(device["maxInputChannels"]), 1), 2)
            device_frames_per_buffer = round(device_rate * 0.032)
            audio_chunks = queue.Queue(maxsize=100)
            callback_errors = queue.Queue(maxsize=1)

            def receive_audio(input_data, frame_count, time_info, status_flags):
                try:
                    if input_data:
                        try:
                            audio_chunks.put_nowait(input_data)
                        except queue.Full:
                            try:
                                audio_chunks.get_nowait()
                                audio_chunks.put_nowait(input_data)
                            except queue.Empty:
                                pass
                    return (None, pa.paContinue)
                except Exception as exc:
                    try:
                        callback_errors.put_nowait(exc)
                    except queue.Full:
                        pass
                    return (None, pa.paAbort)

            try:
                stream = audio.open(
                    format=pa.paInt16,
                    channels=channels,
                    rate=device_rate,
                    frames_per_buffer=device_frames_per_buffer,
                    input=True,
                    input_device_index=loopback_index,
                    stream_callback=receive_audio,
                )
            except Exception as exc:
                raise EngineError(
                    f"'{device['name']}' qurilmasini ochib bo‘lmadi "
                    f"({device_rate} Hz, {channels} kanal). "
                    "Windows ovoz chiqishi ishlayotganini tekshiring. "
                    f"Tafsilot: {exc}"
                ) from exc
            self._status(
                f"Eshitilmoqda: {device['name']} ({device_rate} Hz)"
            )

            segmenter = SpeechSegmenter(vad)
            segments = queue.Queue(maxsize=MAX_PENDING_SEGMENTS)
            threading.Thread(
                target=self._translate_loop,
                args=(segments, whisper, stop_event),
                daemon=True,
            ).start()
            silence_frames = 0
            last_audio_at = time.monotonic()

            while not stop_event.is_set():
                try:
                    raw = audio_chunks.get(timeout=0.032)
                    last_audio_at = time.monotonic()
                except queue.Empty:
                    # Loopback jimlikda ma'lumot yubormaydi, lekin qisqa
                    # kechikish jimlik emas: gap o'rtasiga nol qo'shilmasin.
                    if time.monotonic() - last_audio_at < SILENCE_AFTER_SECONDS:
                        raw = None
                    else:
                        raw = bytes(device_frames_per_buffer * channels * 2)

                try:
                    callback_error = callback_errors.get_nowait()
                except queue.Empty:
                    callback_error = None
                if callback_error is not None:
                    raise EngineError(
                        f"'{device['name']}' ovoz qurilmasida xato: "
                        f"{callback_error}"
                    ) from callback_error
                if not stream.is_active():
                    raise EngineError(
                        f"'{device['name']}' ovoz qurilmasi uzildi yoki "
                        "audio oqimi to‘xtadi. Qurilmani qayta tanlab ko‘ring."
                    )

                if raw is None:
                    continue

                device_samples = (
                    np.frombuffer(raw, dtype=np.int16)
                    .reshape(-1, channels)
                    .astype(np.float32)
                    .mean(axis=1)
                    / 32768.0
                )
                tensor = torch.from_numpy(device_samples)
                tensor = audio_functional.resample(
                    tensor,
                    orig_freq=device_rate,
                    new_freq=16000,
                )
                samples = tensor.numpy()
                if len(samples) == 0:
                    continue

                if np.max(np.abs(samples)) < 0.0005:
                    silence_frames += 1
                    if silence_frames % 50 == 0:
                        self._status("Jimlik: ovozchi gapirmayapti", "idle")
                else:
                    silence_frames = 0

                segment = segmenter.feed(samples, tensor)
                if segment is not None:
                    self._enqueue_segment(segments, segment)

        except EngineError as exc:
            self._status(str(exc), "error")
        except Exception as exc:
            self._status("Xato yuz berdi: " + str(exc), "error")
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            if audio is not None:
                try:
                    audio.terminate()
                except Exception:
                    pass
            if not stop_event.is_set():
                stop_event.set()  # tarjima oqimi ham tugasin
                self.status_queue.put({"kind": "finished"})
            elif stop_event is self._stop_event:
                self._status("To‘xtatildi", "idle")

    def _enqueue_segment(self, segments, segment):
        item = (segment, time.monotonic())
        try:
            segments.put_nowait(item)
        except queue.Full:
            try:
                segments.get_nowait()
            except queue.Empty:
                pass
            segments.put_nowait(item)
            self._status(
                "Kompyuter ulgurmayapti: eng eski gap tashlab ketildi. "
                "Kichikroq Whisper modelini tanlang.",
                "error",
            )

    def _translate_loop(self, segments, whisper, stop_event):
        while not stop_event.is_set():
            try:
                segment, captured_at = segments.get(timeout=0.2)
            except queue.Empty:
                continue
            self._process_segment(segment, whisper, captured_at, stop_event)

    def _find_loopback(self, audio):
        with self._lock:
            selected_index = self.settings.get("loopback_index")
        if selected_index is not None:
            try:
                index = int(selected_index)
                device = audio.get_device_info_by_index(index)
                if device.get("isLoopbackDevice"):
                    return index
            except Exception as exc:
                raise EngineError(
                    "Tanlangan ovoz qurilmasi topilmadi yoki uzildi. "
                    "Ro‘yxatdan boshqa [Loopback] qurilmani tanlang."
                ) from exc
            raise EngineError(
                "Tanlangan qurilma loopback emas. Ro‘yxatdan [Loopback] "
                "bilan tugaydigan qurilmani tanlang."
            )

        loopbacks = [
            i
            for i in range(audio.get_device_count())
            if audio.get_device_info_by_index(i).get("isLoopbackDevice")
        ]
        if not loopbacks:
            raise EngineError(
                "WASAPI loopback qurilma topilmadi. Windows ovoz sozlamalarini tekshiring."
            )
        return loopbacks[0]

    def _translate(self, text, source_code, target_code):
        if time.monotonic() >= self._google_retry_at:
            try:
                translated = GoogleTranslator(
                    source=source_code,
                    target=target_code,
                ).translate(text)
                if translated:
                    return translated
            except Exception:
                self._google_retry_at = time.monotonic() + GOOGLE_RETRY_SECONDS

        if self._offline_translator is None:
            self._status(
                "Google tarjimasi ishlamadi. Oflayn tarjimon tayyorlanmoqda "
                "(birinchi marta ~620 MB yuklanadi)..."
            )
            try:
                self._offline_translator = OfflineTranslator()
            except Exception as exc:
                raise EngineError(
                    f"Google ham, oflayn tarjimon ham ishlamadi: {exc}"
                ) from exc
        translated = self._offline_translator.translate(
            text, source_code, target_code
        )
        self._status("Oflayn tarjimon ishlayapti")
        return translated

    def _process_segment(self, audio_samples, whisper, captured_at, stop_event):
        with self._lock:
            source_name = self.settings.get("source_language", "English")
            target_name = self.settings.get("target_language", "O'zbekcha")

        source_code = LANGUAGE_CODES[source_name]
        target_code = LANGUAGE_CODES[target_name]

        try:
            segments, _ = whisper.transcribe(
                audio_samples,
                language=source_code,
                beam_size=1,
                best_of=1,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            original = " ".join(segment.text.strip() for segment in segments).strip()
            if not original:
                return

            if source_code == target_code:
                translated = original
            else:
                translated = self._translate(original, source_code, target_code)

            if stop_event.is_set():
                return
            latency = time.monotonic() - captured_at
            self.output_queue.put(
                {
                    "original": original,
                    "translated": translated,
                    "latency": latency,
                }
            )
        except Exception as exc:
            message = str(exc)
            if "429" in message or "internet" in message.lower() or "connection" in message.lower():
                self._status("Internet yoki tarjima xizmati ulanishida muammo", "error")
            else:
                self._status("Matnni qayta ishlashda xato: " + message, "error")
