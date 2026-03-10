import os
import json
from datetime import datetime
from PIL import Image, ImageDraw

import torch
import torchvision
from torchvision.transforms import functional as F
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models import ResNet50_Weights
from torchvision.ops import nms


def get_model(num_classes=2):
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


def create_output_dirs():
    run_name = datetime.now().strftime("merge_run_%Y%m%d_%H%M%S")
    run_dir = os.path.join("outputs", "faster_rcnn", "merged_runs_frcnn", run_name)

    frag_dir = os.path.join(run_dir, "fragments")
    merged_dir = os.path.join(run_dir, "merged")
    json_dir = os.path.join(run_dir, "json")

    os.makedirs(frag_dir, exist_ok=True)
    os.makedirs(merged_dir, exist_ok=True)
    os.makedirs(json_dir, exist_ok=True)

    return run_dir, frag_dir, merged_dir, json_dir


def load_model(model_path, device):
    model = get_model(num_classes=2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def predict_fragments(model, image_path, device, score_threshold=0.3, nms_threshold=0.3):
    image = Image.open(image_path).convert("RGB")
    image_tensor = F.to_tensor(image).to(device)

    with torch.no_grad():
        output = model([image_tensor])[0]

    boxes = output["boxes"].detach().cpu()
    scores = output["scores"].detach().cpu()
    labels = output["labels"].detach().cpu()

    keep = scores >= score_threshold
    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]

    if len(boxes) > 0:
        keep_idx = nms(boxes, scores, nms_threshold)
        boxes = boxes[keep_idx]
        scores = scores[keep_idx]
        labels = labels[keep_idx]

    return image, boxes, scores, labels


def expand_box(box, margin, image_w, image_h):
    x1, y1, x2, y2 = box
    x1 = max(0, x1 - margin)
    y1 = max(0, y1 - margin)
    x2 = min(image_w, x2 + margin)
    y2 = min(image_h, y2 + margin)
    return [x1, y1, x2, y2]


def boxes_intersect(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    return (inter_x2 > inter_x1) and (inter_y2 > inter_y1)


def cluster_boxes(boxes, image_size, merge_margin=50):
    """
    กล่องที่ขยายแล้วชนกัน -> อยู่ cluster เดียวกัน
    ใช้ connected components
    """
    image_w, image_h = image_size
    boxes_list = [b.tolist() for b in boxes]

    if len(boxes_list) == 0:
        return []

    expanded = [expand_box(b, merge_margin, image_w, image_h) for b in boxes_list]

    n = len(boxes_list)
    visited = [False] * n
    clusters = []

    for i in range(n):
        if visited[i]:
            continue

        stack = [i]
        visited[i] = True
        cluster = []

        while stack:
            cur = stack.pop()
            cluster.append(cur)

            for j in range(n):
                if visited[j]:
                    continue
                if boxes_intersect(expanded[cur], expanded[j]):
                    visited[j] = True
                    stack.append(j)

        clusters.append(cluster)

    return clusters


def merge_cluster_boxes(boxes, scores, clusters):
    merged_boxes = []
    merged_scores = []
    merged_frag_count = []

    boxes_list = [b.tolist() for b in boxes]
    scores_list = [float(s) for s in scores]

    for cluster in clusters:
        cluster_boxes = [boxes_list[i] for i in cluster]
        cluster_scores = [scores_list[i] for i in cluster]

        x1 = min(b[0] for b in cluster_boxes)
        y1 = min(b[1] for b in cluster_boxes)
        x2 = max(b[2] for b in cluster_boxes)
        y2 = max(b[3] for b in cluster_boxes)

        merged_boxes.append([x1, y1, x2, y2])
        merged_scores.append(max(cluster_scores))
        merged_frag_count.append(len(cluster))

    return merged_boxes, merged_scores, merged_frag_count


def draw_fragment_boxes(image, boxes, scores, save_path):
    img = image.copy()
    draw = ImageDraw.Draw(img)

    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box.tolist()
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        draw.text((x1, max(0, y1 - 15)), f"snake:{float(score):.2f}", fill="red")

    img.save(save_path)
    print(f"Saved fragment image to {save_path}")


def draw_merged_boxes(image, merged_boxes, merged_scores, merged_frag_count, save_path):
    img = image.copy()
    draw = ImageDraw.Draw(img)

    for box, score, frag_count in zip(merged_boxes, merged_scores, merged_frag_count):
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline="lime", width=4)
        draw.text(
            (x1, max(0, y1 - 18)),
            f"snake:{score:.2f} | frags:{frag_count}",
            fill="lime"
        )

    img.save(save_path)
    print(f"Saved merged image to {save_path}")


def save_json_result(image_name, boxes, scores, merged_boxes, merged_scores, merged_frag_count, save_path):
    result = {
        "image_name": image_name,
        "fragment_predictions": [],
        "merged_predictions": []
    }

    for box, score in zip(boxes, scores):
        result["fragment_predictions"].append({
            "bbox_xyxy": [float(v) for v in box.tolist()],
            "score": float(score),
            "class_name": "snake"
        })

    for box, score, frag_count in zip(merged_boxes, merged_scores, merged_frag_count):
        x1, y1, x2, y2 = box
        result["merged_predictions"].append({
            "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
            "score": float(score),
            "class_name": "snake",
            "fragment_count": int(frag_count)
        })

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Saved json to {save_path}")


def process_one_image(model, image_path, device, frag_dir, merged_dir, json_dir,
                      score_threshold=0.3, nms_threshold=0.3, merge_margin=50):
    image_name = os.path.basename(image_path)
    stem = os.path.splitext(image_name)[0]

    image, boxes, scores, labels = predict_fragments(
        model=model,
        image_path=image_path,
        device=device,
        score_threshold=score_threshold,
        nms_threshold=nms_threshold
    )

    image_w, image_h = image.size
    clusters = cluster_boxes(boxes, (image_w, image_h), merge_margin=merge_margin)
    merged_boxes, merged_scores, merged_frag_count = merge_cluster_boxes(boxes, scores, clusters)

    frag_save_path = os.path.join(frag_dir, f"{stem}_fragments.jpg")
    merged_save_path = os.path.join(merged_dir, f"{stem}_merged.jpg")
    json_save_path = os.path.join(json_dir, f"{stem}.json")

    draw_fragment_boxes(image, boxes, scores, frag_save_path)
    draw_merged_boxes(image, merged_boxes, merged_scores, merged_frag_count, merged_save_path)
    save_json_result(image_name, boxes, scores, merged_boxes, merged_scores, merged_frag_count, json_save_path)


def main():
    model_path = r"outputs/faster_rcnn/runs_frcnn/run_20260310_064309/checkpoints/best_fasterrcnn.pth"
    input_dir = r"input_images"

    score_threshold = 0.3
    nms_threshold = 0.3
    merge_margin = 50

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    run_dir, frag_dir, merged_dir, json_dir = create_output_dirs()
    print("Output run:", run_dir)

    model = load_model(model_path, device)

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = [
        os.path.join(input_dir, f)
        for f in os.listdir(input_dir)
        if os.path.splitext(f.lower())[1] in valid_exts
    ]

    if len(image_files) == 0:
        print("No images found in input_images/")
        return

    for image_path in image_files:
        print(f"\nProcessing: {image_path}")
        process_one_image(
            model=model,
            image_path=image_path,
            device=device,
            frag_dir=frag_dir,
            merged_dir=merged_dir,
            json_dir=json_dir,
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            merge_margin=merge_margin
        )

    print("\nDone.")


if __name__ == "__main__":
    main()