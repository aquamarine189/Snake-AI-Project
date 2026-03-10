import os
import json
import copy
from datetime import datetime
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.transforms import functional as F
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models import ResNet50_Weights

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


class CocoDetectionCustom(Dataset):
    def __init__(self, root, annotation_file):
        self.root = root
        self.annotation_file = annotation_file

        with open(annotation_file, "r", encoding="utf-8") as f:
            coco = json.load(f)

        self.images = coco["images"]
        self.annotations = coco["annotations"]

        # บังคับให้เป็น one-class เสมอ
        self.categories = [{"id": 1, "name": "snake"}]

        self.image_id_to_annotations = {}
        for ann in self.annotations:
            image_id = ann["image_id"]
            self.image_id_to_annotations.setdefault(image_id, []).append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_info = self.images[idx]
        image_id = image_info["id"]
        file_name = image_info["file_name"]

        img_path = os.path.join(self.root, file_name)
        image = Image.open(img_path).convert("RGB")

        anns = self.image_id_to_annotations.get(image_id, [])

        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue

            boxes.append([x, y, x + w, y + h])
            labels.append(1)  # บังคับทุกกล่องให้เป็น snake class เดียว
            areas.append(ann.get("area", w * h))
            iscrowd.append(ann.get("iscrowd", 0))

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            areas = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
            areas = torch.tensor(areas, dtype=torch.float32)
            iscrowd = torch.tensor(iscrowd, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([image_id]),
            "area": areas,
            "iscrowd": iscrowd,
        }

        image = F.to_tensor(image)
        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))


def create_run_dirs():
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = os.path.join("runs", run_name)

    checkpoints_dir = os.path.join(run_dir, "checkpoints")
    plots_dir = os.path.join(run_dir, "plots")
    predictions_dir = os.path.join(run_dir, "predictions")

    coco_eval_dir = os.path.join(run_dir, "coco_eval")
    coco_annotations_dir = os.path.join(coco_eval_dir, "annotations")
    coco_predictions_dir = os.path.join(coco_eval_dir, "predictions")

    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(predictions_dir, exist_ok=True)
    os.makedirs(coco_annotations_dir, exist_ok=True)
    os.makedirs(coco_predictions_dir, exist_ok=True)

    return (
        run_dir,
        checkpoints_dir,
        plots_dir,
        predictions_dir,
        coco_eval_dir,
        coco_annotations_dir,
        coco_predictions_dir,
    )


def make_oneclass_coco_json(original_json_path, save_json_path):
    with open(original_json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    new_coco = copy.deepcopy(coco)
    new_coco["categories"] = [{"id": 1, "name": "snake", "supercategory": "none"}]

    for ann in new_coco["annotations"]:
        ann["category_id"] = 1

    with open(save_json_path, "w", encoding="utf-8") as f:
        json.dump(new_coco, f, indent=2)

    print(f"Saved one-class COCO json to {save_json_path}")


def get_model(num_classes):
    anchor_generator = AnchorGenerator(
        sizes=((8,), (16,), (32,), (64,), (128,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5
    )

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=ResNet50_Weights.DEFAULT,
        min_size=800,
        max_size=800,
        rpn_anchor_generator=anchor_generator,
        rpn_pre_nms_top_n_train=2000,
        rpn_post_nms_top_n_train=1000,
        rpn_pre_nms_top_n_test=1000,
        rpn_post_nms_top_n_test=500
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features, num_classes
    )
    return model


def train_one_epoch(model, optimizer, data_loader, device, epoch):
    model.train()
    total_loss = 0.0

    for step, (images, targets) in enumerate(data_loader, start=1):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()

        if step % 10 == 0 or step == 1:
            print(f"Train | Epoch [{epoch}] Step [{step}/{len(data_loader)}] Loss: {losses.item():.4f}")

    avg_loss = total_loss / len(data_loader)
    print(f"Train | Epoch [{epoch}] Average Loss: {avg_loss:.4f}")
    return avg_loss


def evaluate_loss(model, data_loader, device, split_name="Val"):
    model.train()  # ใช้ train mode เพื่อให้ detection model คืน loss
    total_loss = 0.0

    with torch.no_grad():
        for images, targets in data_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            total_loss += losses.item()

    avg_loss = total_loss / len(data_loader)
    print(f"{split_name} | Average Loss: {avg_loss:.4f}")
    return avg_loss


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def evaluate_detection_metrics(model, data_loader, device, score_threshold=0.3, iou_threshold=0.5):
    model.eval()

    total_tp = 0
    total_fp = 0
    total_fn = 0

    with torch.no_grad():
        for images, targets in data_loader:
            images = [img.to(device) for img in images]
            outputs = model(images)

            for output, target in zip(outputs, targets):
                pred_boxes = output["boxes"].detach().cpu()
                pred_scores = output["scores"].detach().cpu()
                gt_boxes = target["boxes"].detach().cpu()

                pred_boxes = pred_boxes[pred_scores >= score_threshold]

                matched_gt = set()
                tp = 0
                fp = 0

                for pred_box in pred_boxes:
                    best_iou = 0.0
                    best_gt_idx = -1

                    for gt_idx, gt_box in enumerate(gt_boxes):
                        if gt_idx in matched_gt:
                            continue
                        iou = compute_iou(pred_box.tolist(), gt_box.tolist())
                        if iou > best_iou:
                            best_iou = iou
                            best_gt_idx = gt_idx

                    if best_iou >= iou_threshold and best_gt_idx != -1:
                        tp += 1
                        matched_gt.add(best_gt_idx)
                    else:
                        fp += 1

                fn = len(gt_boxes) - len(matched_gt)

                total_tp += tp
                total_fp += fp
                total_fn += fn

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    map50 = precision * recall  # แบบง่าย

    print(
        f"Val Metrics (Approx) | Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | mAP@0.5(approx): {map50:.4f}"
    )
    return precision, recall, map50


def evaluate_coco_map(
    model,
    data_loader,
    device,
    gt_json_path,
    pred_json_save_path,
    score_threshold=0.05
):
    model.eval()

    coco_gt = COCO(gt_json_path)
    results = []

    with torch.no_grad():
        for images, targets in data_loader:
            images = [img.to(device) for img in images]
            outputs = model(images)

            for output, target in zip(outputs, targets):
                image_id = int(target["image_id"].item())

                boxes = output["boxes"].detach().cpu()
                scores = output["scores"].detach().cpu()
                labels = output["labels"].detach().cpu()

                for box, score, label in zip(boxes, scores, labels):
                    if float(score) < score_threshold:
                        continue

                    x1, y1, x2, y2 = box.tolist()
                    w = x2 - x1
                    h = y2 - y1

                    results.append({
                        "image_id": image_id,
                        "category_id": 1,   # one-class snake
                        "bbox": [x1, y1, w, h],
                        "score": float(score)
                    })

    with open(pred_json_save_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Saved COCO predictions to {pred_json_save_path}")

    if len(results) == 0:
        print("No predictions for COCO evaluation.")
        return {
            "map5095": 0.0,
            "map50": 0.0,
            "map75": 0.0,
            "apsmall": 0.0,
            "apmedium": 0.0,
            "aplarge": 0.0,
        }

    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stats = coco_eval.stats
    return {
        "map5095": float(stats[0]),
        "map50": float(stats[1]),
        "map75": float(stats[2]),
        "apsmall": float(stats[3]),
        "apmedium": float(stats[4]),
        "aplarge": float(stats[5]),
    }


def save_prediction_image(model, dataset, device, save_path, score_threshold=0.3, sample_index=0):
    model.eval()

    image, _ = dataset[sample_index]
    image_for_model = image.to(device)

    with torch.no_grad():
        output = model([image_for_model])[0]

    image_pil = F.to_pil_image(image.cpu())
    draw = ImageDraw.Draw(image_pil)

    boxes = output["boxes"].detach().cpu()
    labels = output["labels"].detach().cpu()
    scores = output["scores"].detach().cpu()

    # class id → class name
    class_names = {
        1: "snake"
    }

    for box, label, score in zip(boxes, labels, scores):
        if score < score_threshold:
            continue

        x1, y1, x2, y2 = box.tolist()

        class_name = class_names.get(int(label), str(int(label)))

        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        draw.text(
            (x1, max(0, y1 - 15)),
            f"{class_name}:{score:.2f}",
            fill="red"
        )

    image_pil.save(save_path)
    print(f"Saved prediction image to {save_path}")

def plot_loss_history(history, save_path):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 6))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"Saved loss curve to {save_path}")


def plot_approx_metrics(history, save_path):
    epochs = range(1, len(history["precision"]) + 1)

    plt.figure(figsize=(8, 6))
    plt.plot(epochs, history["precision"], label="Precision (approx)")
    plt.plot(epochs, history["recall"], label="Recall (approx)")
    plt.plot(epochs, history["map50_approx"], label="mAP@0.5 (approx)")
    plt.xlabel("Epoch")
    plt.ylabel("Metric")
    plt.title("Validation Metrics (Approx)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"Saved approx metrics curve to {save_path}")


def plot_coco_metrics(history, save_path):
    epochs = range(1, len(history["coco_map5095"]) + 1)

    plt.figure(figsize=(8, 6))
    plt.plot(epochs, history["coco_map5095"], label="mAP@0.50:0.95")
    plt.plot(epochs, history["coco_map50"], label="AP50")
    plt.plot(epochs, history["coco_map75"], label="AP75")
    plt.xlabel("Epoch")
    plt.ylabel("Metric")
    plt.title("COCO Validation Metrics")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"Saved COCO metrics curve to {save_path}")


def main():
    (
        run_dir,
        checkpoints_dir,
        plots_dir,
        predictions_dir,
        coco_eval_dir,
        coco_annotations_dir,
        coco_predictions_dir,
    ) = create_run_dirs()

    print("Run directory:", run_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    train_root = "dataset/train"
    train_ann = "dataset/train/_annotations.coco.json"

    valid_root = "dataset/valid"
    valid_ann = "dataset/valid/_annotations.coco.json"

    test_root = "dataset/test"
    test_ann = "dataset/test/_annotations.coco.json"

    # สร้าง one-class COCO json สำหรับ COCOeval
    valid_oneclass_ann = os.path.join(coco_annotations_dir, "valid_oneclass_coco.json")
    test_oneclass_ann = os.path.join(coco_annotations_dir, "test_oneclass_coco.json")
    make_oneclass_coco_json(valid_ann, valid_oneclass_ann)
    make_oneclass_coco_json(test_ann, test_oneclass_ann)

    train_dataset = CocoDetectionCustom(train_root, train_ann)
    valid_dataset = CocoDetectionCustom(valid_root, valid_ann)
    test_dataset = CocoDetectionCustom(test_root, test_ann)

    num_classes = len(train_dataset.categories) + 1
    print("Num classes (including background):", num_classes)

    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    model = get_model(num_classes)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)

    num_epochs = 15

    history = {
        "train_loss": [],
        "val_loss": [],
        "precision": [],
        "recall": [],
        "map50_approx": [],
        "coco_map5095": [],
        "coco_map50": [],
        "coco_map75": [],
        "coco_apsmall": [],
        "coco_apmedium": [],
        "coco_aplarge": [],
    }

    best_val_loss = float("inf")
    best_model_path = os.path.join(checkpoints_dir, "best_fasterrcnn.pth")

    for epoch in range(1, num_epochs + 1):
        print(f"\n========== Epoch {epoch}/{num_epochs} ==========")

        train_loss = train_one_epoch(model, optimizer, train_loader, device, epoch)
        val_loss = evaluate_loss(model, valid_loader, device, split_name="Val")

        precision, recall, map50_approx = evaluate_detection_metrics(
            model, valid_loader, device, score_threshold=0.3, iou_threshold=0.5
        )

        coco_pred_json = os.path.join(coco_predictions_dir, f"val_epoch_{epoch}_predictions.json")
        coco_metrics = evaluate_coco_map(
            model=model,
            data_loader=valid_loader,
            device=device,
            gt_json_path=valid_oneclass_ann,
            pred_json_save_path=coco_pred_json,
            score_threshold=0.05
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["precision"].append(precision)
        history["recall"].append(recall)
        history["map50_approx"].append(map50_approx)
        history["coco_map5095"].append(coco_metrics["map5095"])
        history["coco_map50"].append(coco_metrics["map50"])
        history["coco_map75"].append(coco_metrics["map75"])
        history["coco_apsmall"].append(coco_metrics["apsmall"])
        history["coco_apmedium"].append(coco_metrics["apmedium"])
        history["coco_aplarge"].append(coco_metrics["aplarge"])

        checkpoint_path = os.path.join(checkpoints_dir, f"fasterrcnn_epoch_{epoch}.pth")
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Saved model to {checkpoint_path}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved best model to {best_model_path}")

        history_path = os.path.join(plots_dir, "training_history.json")
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        coco_history_path = os.path.join(coco_eval_dir, "coco_metrics_history.json")
        with open(coco_history_path, "w", encoding="utf-8") as f:
            json.dump({
                "coco_map5095": history["coco_map5095"],
                "coco_map50": history["coco_map50"],
                "coco_map75": history["coco_map75"],
                "coco_apsmall": history["coco_apsmall"],
                "coco_apmedium": history["coco_apmedium"],
                "coco_aplarge": history["coco_aplarge"],
            }, f, indent=2)

        plot_loss_history(history, save_path=os.path.join(plots_dir, "loss_curve.png"))
        plot_approx_metrics(history, save_path=os.path.join(plots_dir, "approx_metrics_curve.png"))
        plot_coco_metrics(history, save_path=os.path.join(plots_dir, "coco_metrics_curve.png"))

        pred_path = os.path.join(predictions_dir, f"epoch_{epoch}_pred.jpg")
        sample_index = (epoch - 1) % len(valid_dataset)
        save_prediction_image(model, valid_dataset, device, pred_path, score_threshold=0.3, sample_index=sample_index)

    print("\nTraining finished.")

    print("\nEvaluating on test set using best model...")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.to(device)

    test_loss = evaluate_loss(model, test_loader, device, split_name="Test")
    test_precision, test_recall, test_map50_approx = evaluate_detection_metrics(
        model, test_loader, device, score_threshold=0.3, iou_threshold=0.5
    )

    test_coco_pred_json = os.path.join(coco_predictions_dir, "test_predictions.json")
    test_coco_metrics = evaluate_coco_map(
        model=model,
        data_loader=test_loader,
        device=device,
        gt_json_path=test_oneclass_ann,
        pred_json_save_path=test_coco_pred_json,
        score_threshold=0.05
    )

    test_result = {
        "test_loss": test_loss,
        "test_precision": test_precision,
        "test_recall": test_recall,
        "test_map50_approx": test_map50_approx,
        "test_coco_map5095": test_coco_metrics["map5095"],
        "test_coco_map50": test_coco_metrics["map50"],
        "test_coco_map75": test_coco_metrics["map75"],
        "test_coco_apsmall": test_coco_metrics["apsmall"],
        "test_coco_apmedium": test_coco_metrics["apmedium"],
        "test_coco_aplarge": test_coco_metrics["aplarge"],
    }

    test_result_path = os.path.join(run_dir, "test_result.json")
    with open(test_result_path, "w", encoding="utf-8") as f:
        json.dump(test_result, f, indent=2)

    print(f"Saved test result to {test_result_path}")


if __name__ == "__main__":
    main()