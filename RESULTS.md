# Performance Optimization Results

## 1. Overview

This document records the performance improvements made to the Visitor Counter project while preserving the original detection models and visitor-counting outputs.

All evaluations were performed locally on an Apple M5 Mac using CPU-based inference.

## 2. Baseline vs Optimized Performance

| Metric | 4K Sample Video – Baseline | 4K – Optimized | 60s Video – Baseline | 60s – Optimized |
|---|---:|---:|---:|---:|
| Processing FPS | 27.42 | 36.20 | 18.88 | 35.35 |
| p50 Latency (ms) | 1580.4 | 99.8 | 3126.2 | 174.7 |
| p95 Latency (ms) | 2079.5 | 373.0 | 3231.4 | 228.1 |
| Peak RAM (MB) | 1668 | 629 | 904 | 387 |
| Events detected | 12 | 12 | 6 | 6 |
| Unique visitors | 6 | 6 | 3 | 3 |
| Output validation | PASS | PASS | PASS | PASS |

## 3. Optimizations Implemented

### Stage 2A – Persistent ONNX Session
- Reused the ONNX Runtime inference session instead of creating a new session for repeated detection.
- Reduced unnecessary model initialization overhead.

### Stage 2B – Gallery Memory Management
- Limited stored embeddings per visitor to control memory usage.
- Used preallocated NumPy arrays for efficient embedding storage.
- Reused similarity calculations to avoid duplicate computation.

### Stage 2C – CPU Thread Optimization
- Tuned ONNX Runtime CPU thread configuration.
- Used sequential execution with a controlled number of threads.

### Stage 2D-1 – Prefetch Queue Optimization
- Reduced the frame prefetch queue from 48 frames to 4 frames.
- Reduced queue-related waiting time and memory usage.

### Stage 2D-2 – Prepared Mirror Detection
- Reused prepared frame data during normal and mirrored detection.
- Avoided repeating frame preparation when the initial detection returned no faces.
- Verified detection-count and bounding-box parity on a 10-frame comparison.

## 4. Final Performance Improvements

### 4K Sample Video
- Processing speed increased from 27.42 FPS to 36.20 FPS.
- p50 latency decreased from 1580.4 ms to 99.8 ms.
- Peak RAM decreased from 1668 MB to 629 MB.
- All 12 baseline events were matched.

### 60-Second Video
- Processing speed increased from 18.88 FPS to 35.35 FPS.
- p50 latency decreased from 3126.2 ms to 174.7 ms.
- Peak RAM decreased from 904 MB to 387 MB.
- All 6 baseline events were matched.

## 5. Reliability Validation

The optimized pipeline was evaluated using:
- 4K sample video.
- 60-second video.
- Repeated 4K evaluation.
- Process kill-and-rerun evaluation.

The final evaluation checks passed. The kill-and-rerun test also confirmed that the evaluator could rerun into the same output directory and validate the resulting records.

## 6. Conclusion

The optimizations improved processing throughput and reduced memory consumption while maintaining the evaluated visitor events and output validation.

The final implementation retains the original model weights and project workflow.

