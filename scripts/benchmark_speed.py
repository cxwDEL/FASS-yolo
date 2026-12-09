import os
import time
import numpy as np
import torch
from ultralytics import YOLO

MODELS = {
    "YOLOv11-M": "runs/detect/baseline_yolo11m/weights/best.pt",
    "FASS-yolo": "runs/detect/FASS-yolo/weights/best.pt",
}

IMG_SIZE = 640
BATCH_SIZE = 1
WARMUP_ITERS = 50
TEST_ITERS = 500
DEVICE = "cuda:0"

def benchmark_pure_forward(weight_path: str):
    """Benchmark pure network forward pass (FP32, without NMS, fused Conv+BN)."""
    model = YOLO(weight_path)
    try:
        pytorch_model = model.model.fuse().eval().float().to(DEVICE)
    except Exception:
        pytorch_model = model.model.eval().float().to(DEVICE)

    dummy_input = torch.randn(BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE, device=DEVICE, dtype=torch.float32)

    with torch.inference_mode():
        # Warm-up
        for _ in range(WARMUP_ITERS):
            _ = pytorch_model(dummy_input)
        torch.cuda.synchronize()

        # Timed runs
        times_ms = []
        for _ in range(TEST_ITERS):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = pytorch_model(dummy_input)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)

    del model, pytorch_model, dummy_input
    torch.cuda.empty_cache()

    mean_ms = float(np.mean(times_ms))
    std_ms = float(np.std(times_ms))
    fps = 1000.0 / mean_ms
    return mean_ms, std_ms, fps

def benchmark_end_to_end(weight_path: str):
    """Benchmark end-to-end inference (FP32, preprocess + forward + NMS)."""
    model = YOLO(weight_path)
    # Fixed synthetic 640x640 RGB image for consistent input
    rng = np.random.default_rng(42)
    dummy_img = rng.integers(0, 256, size=(IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

    # Warm-up
    for _ in range(WARMUP_ITERS):
        _ = model.predict(dummy_img, imgsz=IMG_SIZE, device=DEVICE, half=False, verbose=False)
    torch.cuda.synchronize()

    # Timed runs
    times_ms = []
    for _ in range(TEST_ITERS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model.predict(dummy_img, imgsz=IMG_SIZE, device=DEVICE, half=False, verbose=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    del model
    torch.cuda.empty_cache()

    mean_ms = float(np.mean(times_ms))
    std_ms = float(np.std(times_ms))
    fps = 1000.0 / mean_ms
    return mean_ms, std_ms, fps

if __name__ == "__main__":
    gpu_name = torch.cuda.get_device_name(0)
    print("=" * 74)
    print("Benchmark Protocol")
    print(f"GPU      : {gpu_name}")
    print(f"PyTorch  : {torch.__version__} | CUDA: {torch.version.cuda}")
    print(f"Settings : FP32 | Batch={BATCH_SIZE} | ImgSz={IMG_SIZE}x{IMG_SIZE} | Warmup={WARMUP_ITERS} | Iters={TEST_ITERS}")
    print("=" * 74)

    pure_res = {}
    e2e_res = {}

    for name, path in MODELS.items():
        if not os.path.exists(path):
            print(f"[Skip] Weights not found ({name}): {path}")
            continue
        print(f"\nBenchmarking: {name} ...")
        pure_res[name] = benchmark_pure_forward(path)
        e2e_res[name] = benchmark_end_to_end(path)

    print("\n" + "=" * 74)
    print("1) Pure Network Forward (FP32, w/o NMS, torch.cuda.synchronize)")
    print("-" * 74)
    print(f"{'Model':14s} | {'Latency (ms)':>20s} | {'FPS':>10s}")
    print("-" * 74)
    for name, (mean_ms, std_ms, fps) in pure_res.items():
        print(f"{name:14s} | {mean_ms:8.2f} ± {std_ms:5.2f} ms | {fps:10.2f}")

    print("\n" + "=" * 74)
    print("2) End-to-End Predict (FP32, w/ Preprocess + NMS, torch.cuda.synchronize)")
    print("-" * 74)
    print(f"{'Model':14s} | {'Latency (ms)':>20s} | {'FPS':>10s}")
    print("-" * 74)
    for name, (mean_ms, std_ms, fps) in e2e_res.items():
        print(f"{name:14s} | {mean_ms:8.2f} ± {std_ms:5.2f} ms | {fps:10.2f}")
    print("=" * 74)
