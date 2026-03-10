import os
import json
import matplotlib.pyplot as plt
from ultralytics import YOLO


def evaluate_one_split(model, data_yaml, split_name, imgsz=960, device=0):
    metrics = model.val(
        data=data_yaml,
        split=split_name,
        imgsz=imgsz,
        device=device,
        plots=False,
        verbose=True
    )

    result = {
        "mAP50_95": float(metrics.box.map),
        "mAP50": float(metrics.box.map50),
        "mAP75": float(metrics.box.map75),
        "Precision": float(metrics.box.mp),
        "Recall": float(metrics.box.mr),
    }

    print(f"\n===== {split_name.upper()} =====")
    for k, v in result.items():
        print(f"{k}: {v:.6f}")

    return result


def plot_split_comparison(train_result, val_result, test_result, save_path):
    metrics = ["mAP50_95", "mAP50", "mAP75", "Precision", "Recall"]
    train_vals = [train_result[m] for m in metrics]
    val_vals = [val_result[m] for m in metrics]
    test_vals = [test_result[m] for m in metrics]

    x = range(len(metrics))
    width = 0.25

    plt.figure(figsize=(10, 6))
    plt.bar([i - width for i in x], train_vals, width=width, label="Train")
    plt.bar(list(x), val_vals, width=width, label="Val")
    plt.bar([i + width for i in x], test_vals, width=width, label="Test")

    plt.xticks(list(x), metrics)
    plt.ylabel("Score")
    plt.title("YOLO26 Train vs Val vs Test")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"Saved comparison plot to: {save_path}")


def main():
    model_path = r"runs\detect\yolo_runs\yolo26_run_20260310_190456\weights\best.pt"
    data_yaml = r"dataset\data.yaml"

    output_dir = r"runs\detect\yolo_runs\yolo26_run_20260310_190456\evaluation_compare"
    os.makedirs(output_dir, exist_ok=True)

    model = YOLO(model_path)

    train_result = evaluate_one_split(model, data_yaml, split_name="train", imgsz=960, device=0)
    val_result = evaluate_one_split(model, data_yaml, split_name="val", imgsz=960, device=0)
    test_result = evaluate_one_split(model, data_yaml, split_name="test", imgsz=960, device=0)

    all_results = {
        "train": train_result,
        "val": val_result,
        "test": test_result
    }

    json_path = os.path.join(output_dir, "train_val_test_comparison.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    plot_path = os.path.join(output_dir, "train_val_test_comparison.png")
    plot_split_comparison(train_result, val_result, test_result, plot_path)

    print(f"Saved comparison json to: {json_path}")


if __name__ == "__main__":
    main()