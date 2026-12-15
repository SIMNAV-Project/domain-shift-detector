class Signal:
    """
    Base class for signals used by MultiSignalDomainShiftDetector.
    Each signal computes a value per frame. Trigger decision is made by the detector, not here.
    """

    # Process a new frame embedding, update internal state
    def update(self, frame_embedding):
        raise NotImplementedError()

    # Return current signal value (float)
    def get_value(self):
        raise NotImplementedError()

    # Clear state, e.g. when switching datasets
    def reset(self):
        raise NotImplementedError()

    # Called after a hotswap — override if the signal needs to react to adaptation
    def on_adaptation(self, top_k_embeddings=None, weights=None):
        pass

    # Called after inference — override if the signal needs model predictions (e.g. entropy)
    def on_prediction(self, preds):
        pass
