import numpy as np

from LISA.domain_shift_detectors.domain_shift_detector import DomainShiftDetector


class DSSDomainShiftDetector(DomainShiftDetector):
    """Implements the Domain Shift Signal (DSS) and Domain Shift Detector (DSD) from
    Chakrabarty, Sreenivas, Biswas, "A Simple Signal for Domain Shift" (ICCV 2023 Workshop),
    Section 5.1 / Algorithm 1:

    the source feature extractor's embeddings are averaged over a batch of `batch_size`
    consecutive frames to obtain the batch-mean feature Ev_f(t). The DSS is the cosine
    DISSIMILARITY between consecutive batch means:
        DSS(t) = 1 - cos(Ev_f(t), Ev_f(t-1))                                        (Eq. 4)
    A domain shift is flagged when DSS(t) exceeds k times a moving average of past DSS
    values:
        DSD(t) = 1{ DSS(t) > k * MovingAverage(DSS) }                               (Eq. 5)
    with k = 3, as reported in the paper for all experiments (Section 6.3).

    The paper leaves the exact form of "MovingAverage(DSS)" unspecified. Here it is an
    exponential moving average over past DSS values only (the current DSS(t) is compared
    against it *before* being folded in, so a shift never smooths its own detection), with
    decay `ema_alpha` exposed as a hyperparameter since the paper does not fix one.
    """
    def __init__(self, batch_size=100, k=3.0, ema_alpha=0.1):
        super(DSSDomainShiftDetector, self).__init__()
        self._batch_size = batch_size  # N: number of frames averaged into each Ev_f(t)
        self._k = k  # k in DSD = 1{DSS > k * MovingAverage(DSS)}; paper reports k = 3
        self._ema_alpha = ema_alpha  # decay of the DSS moving average (not specified by the paper)
        self._current_batch = []  # accumulates embeddings for the batch being formed
        self._last_embedding = None
        self._previous_batch_mean = None  # Ev_f(t-1)
        self._dss = None
        self._moving_average_dss = None
        self._first_frame_seen = False

    def get_name(self) -> str:
        return f"DSS_DSD_bs{self._batch_size}_k{self._k}"

    def process_image_embedding(self, image_embedding):
        self._domain_shift_detected = False
        self._last_embedding = image_embedding

        # Trigger adaptation immediately on the very first frame of the whole sequence,
        # since the first batch mean is not available until `batch_size` frames have arrived.
        if not self._first_frame_seen:
            self._first_frame_seen = True
            self._domain_shift_detected = True

        self._current_batch.append(np.asarray(image_embedding))

        if len(self._current_batch) < self._batch_size:
            return

        batch_mean = np.mean(np.stack(self._current_batch, axis=0), axis=0)
        self._current_batch = []

        # The very first batch has no predecessor to compare against (already handled by the
        # first-frame trigger above), so the DSS/DSD check only applies from the second batch on.
        if self._previous_batch_mean is not None:
            norm = np.linalg.norm(batch_mean) * np.linalg.norm(self._previous_batch_mean)
            cosine_similarity = float(np.dot(batch_mean, self._previous_batch_mean) / norm) if norm > 0 else 1.0
            self._dss = 1.0 - cosine_similarity  # Eq. 4

            # DSD (Eq. 5): compare the current DSS against the moving average of *past* DSS,
            # then fold the current value into the moving average for future comparisons.
            if self._moving_average_dss is not None:
                print(f"DSS: {self._dss:.4f}, moving average: {self._moving_average_dss:.4f}, k * moving average: {self._k * self._moving_average_dss:.4f}")
            else:
                print(f"DSS: {self._dss:.4f}, moving average: None (warm-up)")

            if self._moving_average_dss is not None and self._dss > self._k * self._moving_average_dss:
                print(f">>>>>>Domain shift detected! DSS {self._dss:.4f} > k * moving average {self._k * self._moving_average_dss:.4f}")
                self._domain_shift_detected = True

            if self._moving_average_dss is None:
                self._moving_average_dss = self._dss
            else:
                self._moving_average_dss = (1 - self._ema_alpha) * self._moving_average_dss + self._ema_alpha * self._dss

        self._previous_batch_mean = batch_mean

    def new_dataset(self):
        # Adaptation should only be triggered by the DSS/DSD signal (or the one-time
        # first-frame trigger in process_image_embedding), not by dataset boundaries.
        pass

    def get_embedding_for_indexing(self):
        return self._last_embedding

    def step(self):
        pass

    def get_indicators(self):
        return [self._dss, self._moving_average_dss, self._k]
