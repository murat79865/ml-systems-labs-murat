"""Step 4: knowledge distillation.

Teacher = the oversized baseline (962,926 parameters). Student = smaller CNN with 99,550 parameters
(conv 1->16, conv 16->32, linear 1568->60, linear 60->10). Two students with the SAME initial weights,
data order and 10 epochs:
  * plain:     loss = CE(student, labels)
  * distilled: loss = alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(teacher^T || student^T),
               T = 4, alpha = 0.5; teacher logits computed once for the training set.
Accuracy, size, latency, compute and training-energy estimates are recorded for teacher and students.

Outputs: results/distillation.csv, results/distillation_history.csv, models/student_plain.pt, student_kd.pt
"""

from __future__ import annotations

from common import (KD_ALPHA, KD_T, RESULTS_DIR, STUDENT_EPOCHS, STUDENT_SHAPE, count_params, evaluate, latency,
                    load_data, load_model, logits_of, macs, make_cnn, measure_energy, read_json, save_model,
                    set_seeds, sizes, train, write_csv)


def main() -> None:
    data = load_data()
    teacher, _ = load_model("baseline")
    teacher_logits = logits_of(teacher, data["x_train"])
    rows, hist_rows = [], []
    base = read_json(RESULTS_DIR / "baseline.json")
    t_acc = evaluate(teacher, data["x_test"], data["y_test"])["acc"]
    rows.append({"model": "teacher (baseline)", "params": count_params(teacher), "test_acc": round(t_acc, 4),
                 "macs": macs(teacher)["dense"], **{k: round(v, 4) for k, v in latency(teacher, data["x_test"]).items()},
                 **{k: round(v, 1) for k, v in sizes(teacher).items()}, "epochs": base["epochs"],
                 "train_seconds": round(base["train_seconds"], 1),
                 "train_energy_wh": round(base["train_energy"]["energy_kwh"] * 1000, 4)})
    for name, use_teacher in (("student_plain", False), ("student_kd", True)):
        set_seeds()
        student = make_cnn(*STUDENT_SHAPE)       # identical initial weights for both students
        box = {}
        energy = measure_energy(lambda: box.setdefault("h", train(
            student, data, STUDENT_EPOCHS, teacher_logits=teacher_logits if use_teacher else None,
            T=KD_T, alpha=KD_ALPHA, label=name)), f"train-{name}")
        acc = evaluate(student, data["x_test"], data["y_test"])["acc"]
        agree = float((logits_of(student, data["x_test"]).argmax(1) ==
                       logits_of(teacher, data["x_test"]).argmax(1)).float().mean())
        rows.append({"model": name, "params": count_params(student), "test_acc": round(acc, 4),
                     "macs": macs(student)["dense"],
                     **{k: round(v, 4) for k, v in latency(student, data["x_test"]).items()},
                     **{k: round(v, 1) for k, v in sizes(student).items()}, "epochs": STUDENT_EPOCHS,
                     "train_seconds": round(sum(h["seconds"] for h in box["h"]), 1),
                     "train_energy_wh": round(energy["energy_kwh"] * 1000, 4), "agreement_with_teacher": round(agree, 4)})
        for h in box["h"]:
            hist_rows.append({"model": name, **h})
        save_model(student, name, {"kind": "student", "distilled": use_teacher, "T": KD_T if use_teacher else None,
                                   "alpha": KD_ALPHA if use_teacher else None, "test_acc": acc})
        print(f"{name}: test acc {acc:.4f}, agreement with teacher {agree:.4f}")
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
    write_csv(RESULTS_DIR / "distillation.csv", [{k: r.get(k, "") for k in keys} for r in rows])
    write_csv(RESULTS_DIR / "distillation_history.csv", hist_rows)


if __name__ == "__main__":
    main()
