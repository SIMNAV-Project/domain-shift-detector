from scipy.ndimage import gaussian_filter1d, sobel
import numpy as np

from LISA.domain_shift_detectors.signals.signal import Signal


class VisualChangeSignal(Signal):
    """
    Wraps the CLIP cosine similarity + sobel detection logic as a Signal.
    Same approach as CLIPDomainShiftDetectorSP but as a composable signal.
    Returns 1.0 when a visual domain change is detected, 0.0 otherwise.
    """

    def __init__(self, window=21):
        self._window = window
        self._reset_state()

    def _reset_state(self):
        self._accumulated_embedding = None
        self._stacked_cossim = []
        self._accumulated_sobel = 0
        self._domain_changing = False
        self._count = 0
        self._value = 0.0
        self._indicators = [0.0, 0.0, 0.0, -1]

    def update(self, frame_embedding):
        self._value = 0.0

        alpha = 0.99

        # Compute cosine similarity against accumulated embedding
        if self._accumulated_embedding is None:
            self._accumulated_embedding = frame_embedding
        else:
            dot = np.dot(frame_embedding, self._accumulated_embedding)
            norm_a = np.linalg.norm(frame_embedding)
            norm_b = np.linalg.norm(self._accumulated_embedding)
            cosine_sim = dot / (norm_a * norm_b + 1e-8)

            self._accumulated_embedding = alpha * self._accumulated_embedding + (1 - alpha) * frame_embedding
            self._stacked_cossim.append(cosine_sim)

        # Sobel-based detection after warmup
        alpha_sobel = 0.9
        if self._count >= self._window:
            gaussian_filtered = gaussian_filter1d(
                1 - np.array(self._stacked_cossim[-self._window:]), 6, radius=self._window)

            sobel_value = sobel(gaussian_filtered)[self._window // 2 + 1]

            if not self._domain_changing and self._accumulated_sobel > 0 and self._accumulated_sobel * 10 < sobel_value:
                self._domain_changing = True
            elif self._domain_changing and self._accumulated_sobel < 0:
                self._domain_changing = False
                # Domain stabilized after a change — trigger
                self._value = 1.0

            self._accumulated_sobel = alpha_sobel * self._accumulated_sobel + (1 - alpha_sobel) * sobel_value
            self._indicators = [1-self._stacked_cossim[-1], gaussian_filtered[self._window //2+1], self._accumulated_sobel, 1 if self._domain_changing else -1]
        # Always trigger on first frame
        if self._count == 0:
            self._value = 1.0

        self._count += 1

    def get_value(self):
        return self._value

    def get_indicators(self):
        return self._indicators

    def reset(self):
        self._reset_state()
