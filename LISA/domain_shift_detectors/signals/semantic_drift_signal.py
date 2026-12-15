import torch
import numpy as np
import os
from transformers import CLIPModel, CLIPProcessor
from LISA.domain_shift_detectors.signals.signal import Signal


def _get_or_compute_class_embeddings(class_names, cache_dir=None):
    """Load cached class text embeddings or compute and cache them."""
    if cache_dir is None:
        cache_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'embeddings', 'clip_text')
    os.makedirs(cache_dir, exist_ok=True)

    import hashlib
    cache_key = f"clip_vit_l14_{len(class_names)}_{hashlib.md5(str(class_names).encode()).hexdigest()[:8]}.pt"
    cache_path = os.path.join(cache_dir, cache_key)

    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location='cuda', weights_only=True)

    # Compute once
    model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to("cuda")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    inputs = processor(text=class_names, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        output = model.get_text_features(**inputs)
        if isinstance(output, torch.Tensor):
            embeddings = output
        elif hasattr(output, 'pooler_output') and output.pooler_output is not None:
            embeddings = output.pooler_output
        else:
            embeddings = output[0] if isinstance(output, tuple) else output.last_hidden_state[:, 0]
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

    del model
    torch.cuda.empty_cache()

    torch.save(embeddings, cache_path)
    return embeddings


class SemanticDriftSignal(Signal):
    """
    Measures semantic drift between the current frame's predicted content and
    the content the model was last adapted for.

    Key differences from SemanticConsistencySignal:
    1. Continuous output [0, 1] — not binary. Higher = more semantic change.
    2. Memory bank — stores fingerprints from all past adaptations, detects
       when current content is far from ALL known contexts (truly novel).
    3. Class-level novelty — detects when new dominant classes appear that
       weren't present during adaptation.
    4. No EMA lock-in — compares against a short sliding window of recent
       predictions, not a slowly-converging running average.

    Output interpretation:
    - 0.0 = current semantic content matches what the adapter was trained for
    - 1.0 = completely novel semantic context, adaptation likely needed

    The value is a weighted combination of:
    - Embedding drift: cosine distance between current and reference fingerprint
    - Class novelty: fraction of current dominant classes not seen at adaptation time
    """

    def __init__(self, class_names, window=5, novelty_weight=0.5, top_k_classes=5, max_memory=50, k_nearest_novelty=0):
        """
        Args:
            class_names: list of class names for CLIP text embedding computation
            window: number of recent predictions to average (short window, no EMA)
            novelty_weight: weight of class novelty vs embedding drift [0, 1]
                           0 = pure embedding drift, 1 = pure class novelty
            top_k_classes: number of dominant classes to track
            max_memory: maximum entries in memory bank (oldest evicted first)
        """
        self._class_names = class_names
        self._window = window
        self._novelty_weight = novelty_weight
        self._top_k_classes = top_k_classes
        self._max_memory = max_memory
        self._value = 1.0
        self._k_nearest_novelty = k_nearest_novelty

        # Memory bank: list of (embedding, top_classes) from each adaptation
        self._memory_bank = []

        # Per-frame semantic log
        self._semantic_log = []

        # Sliding window of recent semantic embeddings
        self._recent_embeddings = []
        self._recent_class_sets = []

        # Current frame state
        self._current_embedding = None
        self._current_top_classes = []

        # Pre-compute CLIP text embeddings (cached to disk)
        self._class_text_embeddings = _get_or_compute_class_embeddings(class_names)

    def _compute_semantic_embedding(self, pred_mask):
        """Compute normalized semantic fingerprint from predicted class frequencies."""
        num_classes = self._class_text_embeddings.shape[0]
        counts = torch.bincount(pred_mask.flatten(), minlength=num_classes).float()
        total = counts.sum()
        if total == 0:
            return torch.zeros(self._class_text_embeddings.shape[1], device=self._class_text_embeddings.device)

        freq = counts / total
        embedding = freq @ self._class_text_embeddings
        norm = embedding.norm()
        if norm > 0:
            embedding = embedding / norm
        return embedding

    def _get_top_classes(self, pred_mask):
        """Get top-k classes by pixel count."""
        num_classes = self._class_text_embeddings.shape[0]
        counts = torch.bincount(pred_mask.flatten(), minlength=num_classes).float()
        top_idx = counts.argsort(descending=True)[:self._top_k_classes]
        return set(idx.item() for idx in top_idx if counts[idx] > 0)

    def _compute_embedding_drift(self):
        """Cosine distance between current window mean and closest memory."""
        if not self._memory_bank or not self._recent_embeddings:
            return 1.0

        current = torch.stack(self._recent_embeddings).mean(dim=0)
        current = current / (current.norm() + 1e-8)

        distances = []
        for mem_embedding, _ in self._memory_bank:
            sim = torch.dot(current, mem_embedding).item()
            dist = 1.0 - sim
            distances.append(dist)

        if self._k_nearest_novelty > 0 and len(distances) > self._k_nearest_novelty:
            distances.sort()
            k_nearest_dists = distances[:self._k_nearest_novelty]
            return sum(k_nearest_dists) / len(k_nearest_dists)
        else:
            return min(distances)

    def _compute_class_novelty(self):
        if not self._memory_bank or not self._recent_class_sets:
            return 1.0

        current_classes = set()
        for class_set in self._recent_class_sets:
            current_classes.update(class_set)

        if not current_classes:
            return 0.0

        if self._k_nearest_novelty > 0 and len(self._memory_bank) > self._k_nearest_novelty:
            current = torch.stack(self._recent_embeddings).mean(dim=0)
            current = current / (current.norm() + 1e-8)

            similarities = []
            for i, (mem_embedding, _) in enumerate(self._memory_bank):
                sim = torch.dot(current, mem_embedding).item()
                similarities.append((sim, i))

            similarities.sort(reverse=True)
            top_k_indices = [idx for _, idx in similarities[:self._k_nearest_novelty]]

            known_classes = set()
            for idx in top_k_indices:
                _, mem_classes = self._memory_bank[idx]
                known_classes.update(mem_classes)
        else:
            known_classes = set()
            for _, mem_classes in self._memory_bank:
                known_classes.update(mem_classes)

        novel = current_classes - known_classes
        return len(novel) / len(current_classes)

    def on_prediction(self, preds):
        if preds is None or len(preds) == 0:
            return

        pred_mask = preds[0]["sem_seg"].argmax(dim=0)  # [H, W]

        self._current_embedding = self._compute_semantic_embedding(pred_mask)
        self._current_top_classes = self._get_top_classes(pred_mask)

        # Update sliding window
        self._recent_embeddings.append(self._current_embedding)
        self._recent_class_sets.append(self._current_top_classes)
        if len(self._recent_embeddings) > self._window:
            self._recent_embeddings.pop(0)
            self._recent_class_sets.pop(0)

        # Compute continuous drift value
        if not self._memory_bank:
            self._value = 1.0  # No reference yet, encourage adaptation
        else:
            embedding_drift = self._compute_embedding_drift()
            class_novelty = self._compute_class_novelty()

            # Weighted combination, clamped to [0, 1]
            w = self._novelty_weight
            self._value = min(1.0, (1 - w) * embedding_drift + w * class_novelty)

        # Log per-frame semantic info
        self._semantic_log.append({
            'top_classes': [self._class_names[i] for i in self._current_top_classes if i < len(self._class_names)],
        })

    def on_adaptation(self, top_k_embeddings=None, weights=None):
        """Store current semantic context in memory bank."""
        if self._current_embedding is not None:
            # Use window mean as the memory entry (more stable than single frame)
            if self._recent_embeddings:
                mem_embedding = torch.stack(self._recent_embeddings).mean(dim=0)
                mem_embedding = mem_embedding / (mem_embedding.norm() + 1e-8)
            else:
                mem_embedding = self._current_embedding

            # Union of recent top classes
            mem_classes = set()
            for class_set in self._recent_class_sets:
                mem_classes.update(class_set)

            self._memory_bank.append((mem_embedding, mem_classes))
            # Evict oldest if over capacity
            if len(self._memory_bank) > self._max_memory:
                self._memory_bank.pop(0)

    def update(self, frame_embedding):
        pass

    def get_value(self):
        return self._value

    def get_semantic_log(self):
        return self._semantic_log

    def reset(self):
        self._memory_bank = []
        self._recent_embeddings = []
        self._recent_class_sets = []
        self._current_embedding = None
        self._current_top_classes = []
        self._value = 1.0
        self._semantic_log = []
