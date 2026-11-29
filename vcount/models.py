"""Model loading and CPU thread settings. Models are loaded once, before the frame loop."""
import os

import cv2
import onnxruntime as ort

from .detector import Detector
from .recognition import Embedder


def set_threads(num_threads):
    cores = os.cpu_count() or 1
    if num_threads > 0:
        n = num_threads
    else:
        # Cap auto threads and leave headroom for decoding to avoid oversubscription on small CPU CNNs.
        n = cores if cores <= 4 else min(6, cores - 2)
    cv2.setNumThreads(min(4, n))
    return n


def _session(path, num_threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def load_models(cfg):
    n = set_threads(cfg["num_threads"])
    detector = Detector(
        cfg["models"]["detector"],
        cfg["det_input_size"],
        cfg["det_conf"],
        session=_session(cfg["models"]["detector"], n),
    )
    embedder = Embedder(_session(cfg["models"]["recognizer"], n))
    return detector, embedder
