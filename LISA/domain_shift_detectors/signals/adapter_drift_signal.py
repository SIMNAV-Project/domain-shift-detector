import collections
import numpy as np
from LISA.domain_shift_detectors.signals.signal import Signal


class AdapterDriftSignal(Signal):
    """
    Measures drift between the current domain and the active adapters.

    Domain representation modes (how to represent the current domain):
    - 'frame': current frame embedding
    - 'window': windowed mean of recent frames
    - 'ema': exponential moving average of frames

    Descriptor modes (what to compare against):
    - 'weighted': weighted average of active adapter embeddings (default)
    - 'min': minimum distance to any individual active adapter (closest match)
    - 'max': maximum distance to any individual active adapter (worst match)

    Threshold modes (how to interpret the threshold):
    - 'absolute': trigger when drift > threshold (e.g., 0.1)
    - 'relative': trigger when drift / baseline > threshold (e.g., 1.5)
    - 'zscore': trigger when (drift - mean) / std > threshold (e.g., 2.0)
    """

    # Change defaults here to switch between modes
    def __init__(self, domain_mode='window', descriptor_mode='weighted', threshold_mode='absolute',
                 window=21, ema_alpha=0.99):
        self._domain_mode = domain_mode
        self._descriptor_mode = descriptor_mode
        self._threshold_mode = threshold_mode
        self._window = window
        self._ema_alpha = ema_alpha

        self._adapter_descriptor = None  # For 'weighted' mode
        self._adapter_embeddings = []     # For 'min'/'max' mode — individual adapter embeddings
        self._value = 1.0

        # For windowed mean
        self._image_embeddings = collections.deque()

        # For EMA
        self._accumulated_embedding = None

        # For relative threshold
        self._baseline_drift = None

        # For z-score threshold
        self._drift_history = []

        self._raw_drift = 0.0

    def _get_domain_embedding(self, frame_embedding):
        if self._domain_mode == 'frame':
            return frame_embedding
        elif self._domain_mode == 'window':
            return np.mean(np.array(list(self._image_embeddings)), axis=0)
        elif self._domain_mode == 'ema':
            return self._accumulated_embedding
        else:
            raise ValueError(f'Unknown domain mode: {self._domain_mode}')

    def _cosine_distance(self, a, b):
        dot = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        cosine_sim = dot / (norm_a * norm_b + 1e-8)
        return 1.0 - cosine_sim

    def _compute_raw_drift(self, frame_embedding):
        # Update internal state
        self._image_embeddings.append(frame_embedding)
        if len(self._image_embeddings) > self._window:
            self._image_embeddings.popleft()

        if self._accumulated_embedding is None:
            self._accumulated_embedding = frame_embedding.copy()
        else:
            self._accumulated_embedding = self._ema_alpha * self._accumulated_embedding + (1 - self._ema_alpha) * frame_embedding

        domain_embedding = self._get_domain_embedding(frame_embedding)

        # Compute drift based on descriptor mode
        if self._descriptor_mode == 'weighted':
            return self._cosine_distance(domain_embedding, self._adapter_descriptor)
        elif self._descriptor_mode == 'min':
            # Closest adapter — low value means at least one adapter matches
            distances = [self._cosine_distance(domain_embedding, emb) for emb in self._adapter_embeddings]
            return min(distances) if distances else 1.0
        elif self._descriptor_mode == 'max':
            # Farthest adapter — high value means worst adapter is very far
            distances = [self._cosine_distance(domain_embedding, emb) for emb in self._adapter_embeddings]
            return max(distances) if distances else 1.0
        else:
            raise ValueError(f'Unknown descriptor mode: {self._descriptor_mode}')

    def update(self, frame_embedding):
        if self._adapter_descriptor is None and len(self._adapter_embeddings) == 0:
            self._value = 1.0
            return

        self._raw_drift = self._compute_raw_drift(frame_embedding)
        self._drift_history.append(self._raw_drift)

        # Apply threshold mode
        if self._threshold_mode == 'absolute':
            self._value = self._raw_drift

        elif self._threshold_mode == 'relative':
            if self._baseline_drift is None:
                self._baseline_drift = self._raw_drift
                self._value = 1.0
            else:
                self._value = self._raw_drift / (self._baseline_drift + 1e-8)

        elif self._threshold_mode == 'zscore':
            if len(self._drift_history) < 5:
                self._value = 0.0  # Not enough data yet
            else:
                mean = np.mean(self._drift_history)
                std = np.std(self._drift_history)
                self._value = (self._raw_drift - mean) / (std + 1e-8)

        else:
            raise ValueError(f'Unknown threshold mode: {self._threshold_mode}')

    def get_value(self):
        return self._value

    def reset(self):
        self._adapter_descriptor = None
        self._adapter_embeddings = []
        self._value = 1.0
        self._image_embeddings = collections.deque()
        self._accumulated_embedding = None
        self._baseline_drift = None
        self._drift_history = []
        self._raw_drift = 0.0

    def on_adaptation(self, top_k_embeddings=None, weights=None):
        if top_k_embeddings is None or weights is None:
            return

        # Weighted descriptor
        descriptor = np.zeros_like(top_k_embeddings[0][1])
        for (env_name, embedding), weight in zip(top_k_embeddings, weights):
            descriptor += weight * embedding
        self._adapter_descriptor = descriptor

        # Individual adapter embeddings (for min/max modes)
        self._adapter_embeddings = [embedding for (env_name, embedding) in top_k_embeddings]

        # Reset baseline for relative mode and history for zscore mode
        self._baseline_drift = None
        self._drift_history = []
