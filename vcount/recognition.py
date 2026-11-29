"""ArcFace embeddings and the per-visitor gallery they are matched against."""
import cv2
import numpy as np


class Embedder:
    """InsightFace ArcFace (w600k_mbf). Takes an aligned 112x112 BGR crop, as InsightFace does."""

    def __init__(self, session):
        self.session = session
        self.input_name = session.get_inputs()[0].name

    def embed(self, aligned_bgr):
        # Same preprocessing as insightface ArcFaceONNX: (x - 127.5) / 127.5, BGR -> RGB via swapRB.
        blob = cv2.dnn.blobFromImage(aligned_bgr, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        out = self.session.run(None, {self.input_name: blob})
        v = out[0][0]
        # Unit length, so the dot product of two embeddings is their cosine similarity.
        return v / np.linalg.norm(v)


class Gallery:
    """A few embeddings per face_id; a query matches the id holding its most similar embedding."""

    def __init__(self, threshold, max_per_id=8):
        # match_threshold is a cosine similarity. The default in config.json is a round starting
        # value for w600k_mbf, not tuned on any dataset.
        self.threshold = threshold
        self.max_per_id = max_per_id
        self.embs = {}  # face_id -> list of embeddings; index 0 is the registration embedding
        self._slots = {}  # face_id -> list of row indices in _mat/_ids matching self.embs[face_id]
        self._mat = None
        self._ids = None
        self._count = 0

    def add(self, face_id, emb):
        emb32 = np.asarray(emb, dtype=np.float32)
        lst = self.embs.setdefault(face_id, [])
        slots = self._slots.setdefault(face_id, [])
        if len(lst) >= self.max_per_id:
            if self.max_per_id <= 1:
                return
            # Keep the registration embedding (index 0), overwrite the oldest extra slot in-place.
            del lst[1]
            lst.append(emb32)
            slot = slots.pop(1)
            slots.append(slot)
            self._mat[slot] = emb32
            return

        lst.append(emb32)
        if self._mat is None:
            cap = 64
            self._mat = np.empty((cap, emb32.shape[0]), dtype=np.float32)
            self._ids = np.empty(cap, dtype=np.int64)
        elif self._count == len(self._mat):
            cap = len(self._mat) * 2
            new_mat = np.empty((cap, self._mat.shape[1]), dtype=np.float32)
            new_mat[: self._count] = self._mat
            self._mat = new_mat
            new_ids = np.empty(cap, dtype=np.int64)
            new_ids[: self._count] = self._ids
            self._ids = new_ids

        slot = self._count
        self._mat[slot] = emb32
        self._ids[slot] = face_id
        slots.append(slot)
        self._count += 1

    def similarity(self, face_id, emb):
        slots = self._slots.get(face_id)
        if not slots:
            return -1.0
        emb32 = np.asarray(emb, dtype=np.float32)
        return float(np.max(self._mat[slots] @ emb32))

    def match(self, emb):
        """Best (face_id, similarity); face_id is None when nothing reaches the threshold."""
        best_id, best, _ = self.match_with(emb)
        return best_id, best

    def match_with(self, emb, target_id=None):
        """Best (face_id, similarity, target_similarity) computed in a single matrix multiply."""
        if self._count == 0:
            return None, -1.0, -1.0
        emb32 = np.asarray(emb, dtype=np.float32)
        sims = self._mat[: self._count] @ emb32
        i = int(np.argmax(sims))
        best_id, best = int(self._ids[i]), float(sims[i])
        matched_id = best_id if best >= self.threshold else None
        if target_id is None:
            own = -1.0
        elif best_id == target_id:
            own = best
        else:
            slots = self._slots.get(target_id)
            own = float(np.max(sims[slots])) if slots else -1.0
        return matched_id, best, own
