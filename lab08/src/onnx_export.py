"""Step 4: export to ONNX with torch.onnx.export, verify numerical agreement, run in ONNX Runtime.

Exported (fp32, opset 17, dynamic batch axis): baseline, student_kd, structured_p50 (the student is the model
served in Lab 10; the baseline is benchmarked in Lab 9). For each: onnx.checker, then outputs of PyTorch and
ONNX Runtime (CPUExecutionProvider) compared on all 10,000 test images - max |difference| must be <= 1e-4 -
plus accuracy and latency (batch 1 median of 100 runs, batch 256 median of 20) in both runtimes.

Outputs: results/onnx_check.csv, models/{baseline,student_kd,structured_p50}.onnx
"""

from __future__ import annotations

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import MODELS_DIR, RESULTS_DIR, evaluate, file_size_kb, latency, load_data, load_lab07, write_csv

MODELS = ["baseline", "student_kd", "structured_p50"]
TOL = 1e-4


def export(model, path) -> None:
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), str(path), opset_version=17, input_names=["input"],
                      output_names=["logits"], dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                      do_constant_folding=True)


def ort_session(path):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def main() -> None:
    data = load_data()
    x, y = data["x_test"], data["y_test"]
    rows = []
    for name in MODELS:
        model, meta = load_lab07(name)
        path = MODELS_DIR / f"{name}.onnx"
        export(model, path)
        onnx.checker.check_model(onnx.load(str(path)))
        sess = ort_session(path)

        def run_ort(t, sess=sess):
            return sess.run(None, {"input": t.numpy()})[0]

        with torch.inference_mode():
            ref = torch.cat([model(x[i:i + 1000]) for i in range(0, len(x), 1000)]).numpy()
        got = np.concatenate([run_ort(x[i:i + 1000]) for i in range(0, len(x), 1000)])
        max_diff = float(np.abs(ref - got).max())
        lat_pt = latency(model, x)
        lat_ort = latency(run_ort, x)
        rows.append({"model": name, "opset": 17, "onnx_kb": round(file_size_kb(path)["size_kb"], 1),
                     "max_abs_diff": f"{max_diff:.2e}", "mean_abs_diff": f"{float(np.abs(ref - got).mean()):.2e}",
                     "within_1e-4": max_diff <= TOL,
                     "same_argmax": f"{float(np.mean(ref.argmax(1) == got.argmax(1))):.4f}",
                     "acc_pytorch": round(evaluate(model, x, y), 4), "acc_onnxruntime": round(evaluate(run_ort, x, y), 4),
                     "pytorch_b1_ms": round(lat_pt["b1_median_ms"], 4), "ort_b1_ms": round(lat_ort["b1_median_ms"], 4),
                     "pytorch_b256_ms": round(lat_pt["b256_median_ms"], 3), "ort_b256_ms": round(lat_ort["b256_median_ms"], 3),
                     "ort_version": ort.__version__})
        print(f"{name:<15} max|diff| {max_diff:.2e} ({'OK' if max_diff <= TOL else 'FAIL'})  "
              f"PyTorch b1 {lat_pt['b1_median_ms']:.3f} ms  ORT b1 {lat_ort['b1_median_ms']:.3f} ms")
        if max_diff > TOL:
            raise SystemExit(f"{name}: ONNX output differs by {max_diff:.2e} > {TOL}")
    write_csv(RESULTS_DIR / "onnx_check.csv", rows)


if __name__ == "__main__":
    main()
