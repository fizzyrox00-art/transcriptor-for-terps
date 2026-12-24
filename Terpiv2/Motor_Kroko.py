import os
import numpy as np
import sherpa_onnx


class MotorKroko:

    def __init__(self, model_dir, num_threads=2):
        self.model_dir = model_dir
        self.num_threads = num_threads
        self._recognizer = None
        self._stream = None
        self._crear_recognizer()

    def _crear_recognizer(self):
        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=os.path.join(self.model_dir, "tokens.txt"),
            encoder=os.path.join(self.model_dir, "encoder.onnx"),
            decoder=os.path.join(self.model_dir, "decoder.onnx"),
            joiner=os.path.join(self.model_dir, "joiner.onnx"),
            num_threads=self.num_threads,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="modified_beam_search",
            max_active_paths=4,
        )
        self._stream = self._recognizer.create_stream()

    def reset(self):
        self._stream = self._recognizer.create_stream()

    def accept_waveform(self, audio_16k_int16):
        audio_f32 = audio_16k_int16.astype(np.float32) / 32768.0
        self._stream.accept_waveform(16000, audio_f32)
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)

    def get_partial(self):
        return self._recognizer.get_result(self._stream).strip()

    def finalizar(self):
        self._stream.accept_waveform(16000, np.zeros(20000, dtype=np.float32))
        self._stream.input_finished()
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        return self._recognizer.get_result(self._stream).strip()
