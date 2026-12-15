import collections
import numpy as np
from LISA.domain_shift_detectors.domain_shift_detector import DomainShiftDetector


class MultiSignalDomainShiftDetector(DomainShiftDetector):
    """
    Combines multiple signals to decide when to trigger adaptation.
    Plugs into the existing tf-ctta loop like any other DomainShiftDetector.

    Fusion modes:
    - 'and': trigger only if ALL signals exceed their threshold (original)
    - 'or': trigger if ANY signal exceeds its threshold
    - 'majority': trigger if more than half of the signals exceed their threshold
    - 'weighted': weighted sum of signal values (normalized by threshold) > fusion_threshold
    - 'hierarchical': S1 as primary trigger confirmed by S2 or S4;
                      without S1, requires both S2 AND S4 to agree.
                      Signals must be passed in order: [S1, S2, S4].
    """
    def __init__(self, signals, thresholds, window=21, use_last_embedding=False, swap_margin=0.0,
                 fusion='and', weights=None, fusion_threshold=0.5,
                 accumulator_decay=0.0, accumulator_threshold=0.0, continuous=False):
        super(MultiSignalDomainShiftDetector, self).__init__()

        assert len(signals) == len(thresholds), 'Each signal needs a threshold'
        valid_fusions = ('and', 'or', 'majority', 'weighted', 'hierarchical')
        assert fusion in valid_fusions, f'Unknown fusion: {fusion}. Choose from {valid_fusions}'

        if fusion == 'hierarchical':
            assert len(signals) == 3, 'Hierarchical fusion requires exactly 3 signals [S1, S2, S4]'

        self._signals = signals
        self._thresholds = thresholds
        self._last_embedding = None
        self._window = window
        self._use_last_embedding = use_last_embedding
        self._image_embeddings = collections.deque()
        self._count = 0
        self._signal_log = []
        self._active_adapter_embedding = None
        self._swap_margin = swap_margin
        self._fusion = fusion
        self._fusion_threshold = fusion_threshold
        self._continuous = continuous

        # Confidence accumulator: accumulates evidence over time
        # accumulator_decay: how much the accumulator decays per frame (leak rate)
        # accumulator_threshold: trigger only when accumulator exceeds this
        # If both are 0, accumulator is disabled (instant trigger like before)
        self._accumulator_decay = accumulator_decay
        self._accumulator_threshold = accumulator_threshold
        self._accumulator = 0.0
        self._use_accumulator = accumulator_threshold > 0

        # Weights for weighted fusion (default: equal)
        if weights is not None:
            assert len(weights) == len(signals), 'Each signal needs a weight'
            self._weights = np.array(weights, dtype=float)
            self._weights /= self._weights.sum()
        else:
            self._weights = np.ones(len(signals)) / len(signals)

    def get_name(self) -> str:
        signal_names = [type(s).__name__ for s in self._signals]
        name = f"MULTI_SIGNAL_{'_'.join(signal_names)}"
        if self._fusion != 'and':
            name += f"_{self._fusion}"
            if self._fusion == 'weighted':
                name += f"_thr{self._fusion_threshold}"
        if self._use_accumulator:
            name += f"_acc{self._accumulator_threshold}_d{self._accumulator_decay}"
        if self._swap_margin > 0:
            name += f"_swap{self._swap_margin}"
        return name

    def _apply_fusion(self):
        """Apply the selected fusion logic to determine if adaptation should trigger."""
        # Per-signal: does each signal exceed its threshold?
        active = [
            signal.get_value() > threshold
            for signal, threshold in zip(self._signals, self._thresholds)
        ]

        if self._fusion == 'and':
            return all(active)

        elif self._fusion == 'or':
            return any(active)

        elif self._fusion == 'majority':
            return sum(active) > len(active) / 2

        elif self._fusion == 'weighted':
            # Continuous: normalize each signal value by its threshold, then weighted sum
            normalized = [
                signal.get_value() / (threshold + 1e-8)
                for signal, threshold in zip(self._signals, self._thresholds)
            ]
            score = sum(w * v for w, v in zip(self._weights, normalized))
            return score > self._fusion_threshold

        elif self._fusion == 'hierarchical':
            # Signals are [S1, S2, S4] in order
            s1_active = active[0]
            s2_active = active[1]
            s4_active = active[2]

            if s1_active:
                # S1 fires → need S2 OR S4 to confirm
                return s2_active or s4_active
            else:
                # S1 quiet → need BOTH S2 AND S4 (stronger evidence for gradual shift)
                return s2_active and s4_active

        return False

    def _compute_fusion_score(self):
        """Compute a continuous fusion score for the accumulator.
        Returns a value indicating how much evidence this frame contributes.
        Positive = evidence for domain shift, near-zero = no evidence."""
        # Normalize each signal by its threshold: >1 means above threshold
        normalized = [
            signal.get_value() / (threshold + 1e-8)
            for signal, threshold in zip(self._signals, self._thresholds)
        ]

        if self._fusion == 'hierarchical':
            # S1 contributes more when it fires, S2/S4 confirm
            s1, s2, s4 = normalized
            if s1 > 1.0:
                # S1 active: score from best confirming signal
                return s1 * max(s2, s4) / 2.0
            else:
                # S1 quiet: only accumulate if both S2 and S4 show drift
                return min(s2, s4) / 3.0 if s2 > 1.0 and s4 > 1.0 else 0.0

        elif self._fusion == 'majority':
            # Score = fraction of signals above threshold
            active_count = sum(1 for v in normalized if v > 1.0)
            return active_count / len(normalized)

        else:
            # Default: weighted mean of normalized values (clipped to positive)
            return max(0.0, sum(w * max(0, v - 1.0) for w, v in zip(self._weights, normalized)))

    def process_image_embedding(self, image_embedding):
        # Reset domain adaptation
        self._domain_shift_detected = False
        self._last_embedding = image_embedding

        # Keep recent embeddings for windowed mean indexing
        self._image_embeddings.append(image_embedding)
        if len(self._image_embeddings) > self._window:
            self._image_embeddings.popleft()

        # Update all signals with the new frame
        for signal in self._signals:
            signal.update(image_embedding)

        # Always trigger on first frame
        if self._count == 0:
            self._domain_shift_detected = True
        elif self._use_accumulator:
            # Confidence accumulator: build evidence over time
            fusion_score = self._compute_fusion_score()
            self._accumulator = max(0.0, self._accumulator + fusion_score - self._accumulator_decay)
            if self._accumulator >= self._accumulator_threshold:
                self._domain_shift_detected = True
        else:
            self._domain_shift_detected = self._apply_fusion()

        self._count += 1

        # Log signal values for this frame
        entry = {'frame': self._count - 1, 'triggered': bool(self._domain_shift_detected)}
        for signal in self._signals:
            entry[type(signal).__name__] = float(signal.get_value())
        if self._use_accumulator:
            entry['accumulator'] = float(self._accumulator)
            if self._domain_shift_detected:
                self._accumulator = 0.0  # reset after logging
        
        # Add visual change indicators 
        for signal in self._signals:
            if hasattr(signal, 'get_indicators'):
                entry[f'{type(signal).__name__}_indicators'] = signal.get_indicators()

        self._signal_log.append(entry)
    def on_adaptation(self, top_k_embeddings=None, weights=None):
        # Forward to all signals so they can update their references
        for signal in self._signals:
            signal.on_adaptation(top_k_embeddings, weights)

        # Track active adapter embedding for should_swap
        if top_k_embeddings is not None and weights is not None:
            descriptor = np.zeros_like(top_k_embeddings[0][1])
            for (_, embedding), weight in zip(top_k_embeddings, weights):
                descriptor += weight * embedding
            self._active_adapter_embedding = descriptor

    def on_prediction(self, preds):
        # Forward to all signals so they can react to model output (e.g. entropy)
        for signal in self._signals:
            signal.on_prediction(preds)

    def new_dataset(self):
        if self._continuous:
            # Sequence mode: don't reset state, let detector decide naturally
            # Only clear the embedding window (new scene = new visual context)
            self._image_embeddings = collections.deque()
            return

        # Per-scene mode: full reset
        for signal in self._signals:
            signal.reset()
        self._image_embeddings = collections.deque()
        self._count = 0
        self._active_adapter_embedding = None
        self._accumulator = 0.0

    def _cosine_distance(self, a, b):
        dot = np.dot(a, b)
        return 1.0 - dot / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)

    def should_swap(self, embedding_for_indexing, top_k_embeddings, weights):
        if self._active_adapter_embedding is None:
            return True

        current_dist = self._cosine_distance(embedding_for_indexing, self._active_adapter_embedding)

        candidate_embedding = np.zeros_like(embedding_for_indexing)
        for (_, emb), w in zip(top_k_embeddings, weights):
            candidate_embedding += w * emb
        candidate_dist = self._cosine_distance(embedding_for_indexing, candidate_embedding)

        return candidate_dist < current_dist - self._swap_margin

    def get_signal_log(self):
        return self._signal_log

    def get_embedding_for_indexing(self):
        # Same approach as CLIPDomainShiftDetectorSP
        if self._use_last_embedding:
            return self._last_embedding
        return np.mean(np.array(list(self._image_embeddings)[-self._window:]), axis=0)

    def step(self):
        pass

    def get_indicators(self):
        return [signal.get_value() for signal in self._signals]
