import torch
from LISA.domain_shift_detectors.domain_shift_detector import DomainShiftDetector


class EntropyDomainShiftDetector(DomainShiftDetector):
    """Implements the entropy-based shift detector from "EmbodiTTA: Resource-Efficient
    Test-Time Adaptation for Embodied Visual Systems" (arXiv:2505.00986), Section III-A1:
    a continuously-updated EMA of prediction entropy (EMA_sample) is compared against a
    baseline (EMA_base) snapshotted a fixed number of frames after each adaptation; a shift
    is flagged when EMA_sample - EMA_base exceeds a fixed threshold EMA_thr.
    """
    def __init__(self, window=50, ema_threshold=0.05):
        super(EntropyDomainShiftDetector, self).__init__()
        self._last_embedding = None
        self._entropy = None
        self._first_adaptation = False
        self._ema_entropy = None  # EMA_sample: continuously updated every frame
        self._ema_base = None  # EMA_base: frozen snapshot of _ema_entropy taken after the warm-up window
        self._alpha = 1-0.995  # momentum m in the paper's EMA formula
        self._ema_threshold = ema_threshold  # EMA_thr: fixed threshold on EMA_sample - EMA_base
        self._window = window  # frames after an adaptation used to (re-)establish the baseline
        self._count = 0
        self._accumulating_entropy = False

    def get_name(self) -> str:
        return f"Entropy_DSD_w{self._window}_t{self._ema_threshold}"

    def process_image_embedding(self, image_embedding):
        self._last_embedding = image_embedding
        if not self._first_adaptation:
            self._first_adaptation = True
            self._domain_shift_detected = True

    def on_prediction(self, preds):
        # Prediction values [C, H, W] where C is the number of classes, H and W are the height and width of the image.
        prediction = preds[0]['sem_seg']

        # sed_model's inference branch already applies sigmoid to the raw logits
        # (see sed_model.py: `outputs = outputs[0].sigmoid()`), so each class channel
        # is an independent per-pixel probability rather than a softmax distribution.
        # Entropy is therefore the per-pixel binary entropy summed over classes,
        # averaged over the image.
        probs = prediction.clamp(1e-8, 1 - 1e-8)
        pixel_entropy = -(probs * torch.log(probs) + (1 - probs) * torch.log(1 - probs)).sum(dim=0)
        self._entropy = pixel_entropy.mean().item()

        # EMA_sample (paper Eq. 1): updated every frame, never frozen
        if self._ema_entropy is None:
            self._ema_entropy = self._entropy
        else:
            self._ema_entropy = (1-self._alpha) * self._ema_entropy + self._alpha * self._entropy

        # When shift is detected, start (re-)collecting the baseline for a certain number of frames
        if self._domain_shift_detected:
            self._count = 0
            self._accumulating_entropy = True

        # After domain shift is detected, accumulate entropy for a certain number of frames
        if self._accumulating_entropy:
            print(f"Accumulating....")
            # Never trigger adaptation while (re-)establishing the baseline
            self._domain_shift_detected = False
            self._count += 1

            if self._count >= self._window:
                self._accumulating_entropy = False
                self._ema_base = self._ema_entropy  # snapshot EMA_sample as the new baseline

        else:

            # Check for domain shift detection: EMA_sample - EMA_base > EMA_thr
            print(f"EMA_sample: {self._ema_entropy:.4f}, EMA_base: {self._ema_base:.4f}, EMA_thr: {self._ema_threshold:.4f}")
            if self._ema_base is not None and self._ema_entropy - self._ema_base > self._ema_threshold:
                self._domain_shift_detected = True

    def new_dataset(self):
        # Adaptation should only be triggered by the entropy signal (or the one-time
        # first-frame trigger in process_image_embedding), not by dataset boundaries.
        pass
    
    def get_embedding_for_indexing(self):
        return self._last_embedding
    
    def step(self):
        pass
    
    def get_indicators(self):
        return [self._ema_base, self._ema_entropy, self._entropy]