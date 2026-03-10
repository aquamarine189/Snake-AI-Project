import os
import json
import copy
from PIL import Image
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.transforms import functional as F
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models import ResNet50_Weights

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# =========================
# Dataset
# =========================
class CocoDetectionCustom(Dataset):
    def __init__(self, root, annotation_file):
        self.root = root
        self.annotation_file = annotation_file

        with open(annotation_file, "r", encoding="utf-8") as f:
            coco = json.load(f)

        self.images = coco["images"]
        self.annotations = coco["annotations"]

        # one-class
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
            labels.append(1)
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


# =========================
# Model
# =========================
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


# =========================
# Utility
# =========================
def make_oneclass_coco_json(original_json_path, save_json_path):
    with open(original_json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    new_coco = copy.deepcopy(coco)
    new_coco["categories"] = [{"id": 1, "name": "snake", "supercategory": "none"}]

    for ann in new_coco["annotations"]:
        ann["category_id"] = 1

    with open(save_json_path, "w", encoding="utf-8") as f:
        json.dump(new_coco, f, indent=2)


def evaluate_loss(model, data_loader, device, split_name="Val"):
    model.train()
    total_loss = 0.0

    with torch.no_grad():
        for images, targets in data_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            total_loss += losses.item()

    avg_loss = total_loss / len(data_loader)
    print(f"{split_name} | Loss: {avg_loss:.4f}")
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
    map50_approx = precision * recall

    return precision, recall, map50_approx


def evaluate_coco_map(model, data_loader, device, gt_json_path, pred_json_save_path, score_threshold=0.05):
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

                for box, score in zip(boxes, scores):
                    if float(score) < score_threshold:
                        continue

                    x1, y1, x2, y2 = box.tolist()
                    w = x2 - x1
                    h = y2 - y1

                    results.append({
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": [x1, y1, w, h],
                        "score": float(score)
                    })

    with open(pred_json_save_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    if len(results) == 0:
        return {
            "coco_map5095": 0.0,
            "coco_map50": 0.0,
            "coco_map75": 0.0,
            "coco_apsmall": 0.0,
            "coco_apmedium": 0.0,
            "coco_aplarge": 0.0,
        }

    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stats = coco_eval.stats
    return {
        "coco_map5095": float(stats[0]),
        "coco_map50": float(stats[1]),
        "coco_map75": float(stats[2]),
        "coco_apsmall": float(stats[3]),
        "coco_apmedium": float(stats[4]),
        "coco_aplarge": float(stats[5]),
    }


def evaluate_split(model, data_loader, device, split_name, oneclass_gt_json, pred_json_save_path):
    loss = evaluate_loss(model, data_loader, device, split_name=split_name)
    precision, recall, map50_approx = evaluate_detection_metrics(
        model, data_loader, device, score_threshold=0.3, iou_threshold=0.5
    )
    coco_metrics = evaluate_coco_map(
        model, data_loader, device, oneclass_gt_json, pred_json_save_path, score_threshold=0.05
    )

    result = {
        "loss": loss,
        "precision": precision,
        "recall": recall,
        "map50_approx": map50_approx,
        **coco_metrics
    }

    print(f"\n===== {split_name.upper()} =====")
    for k, v in result.items():
        print(f"{k}: {v:.4f}")

    return result


def plot_split_comparison(train_result, val_result, test_result, save_path):
    metrics = ["loss", "coco_map5095", "coco_map50", "precision", "recall"]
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
    plt.ylabel("Value")
    plt.title("Train vs Val vs Test Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"Saved comparison plot to {save_path}")


def main():
    # ใส่ path ของ best model ที่ต้องการวัด
    best_model_path = r"runs/run_20260310_064309/checkpoints/best_fasterrcnn.pth"

    output_dir = r"runs/run_20260310_064309/evaluation_compare"
    os.makedirs(output_dir, exist_ok=True)

    coco_ann_dir = os.path.join(output_dir, "coco_annotations")
    coco_pred_dir = os.path.join(output_dir, "coco_predictions")
    os.makedirs(coco_ann_dir, exist_ok=True)
    os.makedirs(coco_pred_dir, exist_ok=True)

    train_root = "dataset/train"
    train_ann = "dataset/train/_annotations.coco.json"

    valid_root = "dataset/valid"
    valid_ann = "dataset/valid/_annotations.coco.json"

    test_root = "dataset/test"
    test_ann = "dataset/test/_annotations.coco.json"

    train_oneclass_ann = os.path.join(coco_ann_dir, "train_oneclass.json")
    valid_oneclass_ann = os.path.join(coco_ann_dir, "valid_oneclass.json")
    test_oneclass_ann = os.path.join(coco_ann_dir, "test_oneclass.json")

    make_oneclass_coco_json(train_ann, train_oneclass_ann)
    make_oneclass_coco_json(valid_ann, valid_oneclass_ann)
    make_oneclass_coco_json(test_ann, test_oneclass_ann)

    train_dataset = CocoDetectionCustom(train_root, train_ann)
    valid_dataset = CocoDetectionCustom(valid_root, valid_ann)
    test_dataset = CocoDetectionCustom(test_root, test_ann)

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    num_classes = 2
    model = get_model(num_classes)
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.to(device)

    train_result = evaluate_split(
        model,
        train_loader,
        device,
        "Train",
        train_oneclass_ann,
        os.path.join(coco_pred_dir, "train_predictions.json")
    )

    val_result = evaluate_split(
        model,
        valid_loader,
        device,
        "Val",
        valid_oneclass_ann,
        os.path.join(coco_pred_dir, "val_predictions.json")
    )

    test_result = evaluate_split(
        model,
        test_loader,
        device,
        "Test",
        test_oneclass_ann,
        os.path.join(coco_pred_dir, "test_predictions.json")
    )

    all_results = {
        "train": train_result,
        "val": val_result,
        "test": test_result
    }

    result_json_path = os.path.join(output_dir, "train_val_test_comparison.json")
    with open(result_json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    plot_split_comparison(
        train_result,
        val_result,
        test_result,
        save_path=os.path.join(output_dir, "train_val_test_comparison.png")
    )

    print(f"\nSaved comparison json to {result_json_path}")


if __name__ == "__main__":
    main()