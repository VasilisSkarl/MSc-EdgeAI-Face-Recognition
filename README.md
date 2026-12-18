# Edge AI Face Recognition Optimization via TFLite Dynamic Range Quantization

This repository contains the Google Colab notebook (`EdgeAI.ipynb`) developed for my MSc Artificial Intelligence thesis:
**"Optimizing Deep Face Recognition Models for Edge AI Computer Vision Deployments"**.

## Project Overview
The notebook demonstrates converting a pretrained **ArcFace** face recognition model (accessed via the **DeepFace** framework) to **TensorFlow Lite (TFLite)** using **Post-Training Dynamic Range Quantization** (`tf.lite.Optimize.DEFAULT`), reducing model size for resource-constrained deployment scenarios while maintaining FP32 input/output tensors.

## Technical Pipeline
- **Base Architecture:** Pretrained ArcFace backbone via `DeepFace.build_model("ArcFace")` (512-D embeddings).
- **Quantization Strategy:** TFLite Post-Training Dynamic Range Quantization (`tf.lite.Optimize.DEFAULT`), compressing weights to INT8 precision while keeping input/output tensors in FP32. *(Full-integer INT8 activation quantization with a representative calibration dataset is noted as future work.)*
- **Runtime & Benchmarking:** `tf.lite.Interpreter` executed in Google Colab (1 warm-up + 10 timed runs with a random FP32 input tensor).
- **Evaluation:** Cosine Similarity check on sample verification pairs (112x112 resized inputs).

## Recorded Results (from `EdgeAI.ipynb`)
- **Model Size:** `32.75 MB` quantized TFLite file vs. `137 MB` reference ArcFace size (`76.1%` size reduction, ~4.18x smaller).
- **TFLite Inference Latency (Colab):** `146.89 ms` average over 10 runs *(measured on Colab, no FP32 baseline benchmark included in this notebook).*
- **Inter-Class Verification (Quantized TFLite, no detector, `/255.0` scaling):** Cosine Similarity = `0.2241` (2 different identities).
- **Intra-Class Verification (Baseline DeepFace ArcFace + MTCNN detector):** Cosine Similarity = `0.6248` (same identity, 2 images).

## Notes & Limitations
- The notebook references private Google Drive image paths (`/content/drive/MyDrive/Colab Notebooks/...`) that are not bundled in this repository.
- To run a direct before-vs-after accuracy and latency comparison, both FP32 and quantized models should be evaluated on a standardized benchmark (e.g., LFW) using identical face detection, alignment, and preprocessing pipelines.
