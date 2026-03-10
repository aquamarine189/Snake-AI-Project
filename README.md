# Snake AI Project

โปรเจคสำหรับการฝึกและทดสอบโมเดล YOLO26 และ Faster R-CNN

## 📁 โครงสร้างไฟล์

```
snake-ai-project/
├── scripts/                          # ไฟล์ Python สำหรับ training, evaluation, inference
│   ├── check_gpu.py                 # ตรวจสอบ GPU
│   ├── download_dataset.py           # ดาวน์โหลด dataset
│   ├── train_yolo26.py              # ฝึก YOLO26 model
│   ├── train_frcnn.py               # ฝึก Faster R-CNN model
│   ├── evaluate_yolo26.py           # ประเมิน YOLO26 model
│   ├── evaluate_best_frcnn.py       # ประเมิน Faster R-CNN model
│   ├── infer_merge_yolo26.py        # Inference YOLO26 และรวมผลลัพธ์
│   └── infer_merge_frcnn.py         # Inference Faster R-CNN และรวมผลลัพธ์
│
├── models/                           # ไฟล์ Pre-trained models
│   └── yolo26n.pt                   # YOLO26 nano model
│
├── data/                             # ข้อมูล training และ inference
│   ├── dataset/                      # Dataset ตั้งต้น
│   ├── input_images/                 # รูปภาพสำหรับ inference
│   └── roboflow.zip                  # Original dataset package
│
├── outputs/                          # ผลลัพธ์จาก training/inference
│   ├── faster_rcnn/                  # ผลลัพธ์ Faster R-CNN
│   │   ├── merged_runs_frcnn/
│   │   └── runs_frcnn/
│   ├── yolo26/                       # ผลลัพธ์ YOLO26
│   │   └── evaluation/
│   └── runs/                         # Training logs
│
├── config/                           # ไฟล์ configuration (สำหรับอนาคต)
│
├── requirements.txt                  # Python dependencies
├── README.md                         # โปรเจค documentation
├── .gitignore                        # Git ignore file
└── snake-env/                        # Virtual environment
```

## 🚀 วิธีใช้

### 1. ติดตั้ง Dependencies
```bash
pip install -r requirements.txt
```

### 2. ตรวจสอบ GPU
```bash
python scripts/check_gpu.py
```

### 3. ดาวน์โหลด Dataset
```bash
python scripts/download_dataset.py
```

### 4. ฝึก Model
```bash
# YOLO26
python scripts/train_yolo26.py

# Faster R-CNN
python scripts/train_frcnn.py
```

### 5. ประเมินผล
```bash
# YOLO26
python scripts/evaluate_yolo26.py

# Faster R-CNN
python scripts/evaluate_best_frcnn.py
```

### 6. Inference
```bash
# YOLO26
python scripts/infer_merge_yolo26.py

# Faster R-CNN
python scripts/infer_merge_frcnn.py
```

## 📊 Models

- **YOLO26**: Nano version (yolo26n.pt)
- **Faster R-CNN**: PyTorch implementation

## 📝 Notes

- หมายเหตุเพิ่มเติมตามต้องการ

## 📧 Contact

หากมีข้อมูลเพิ่มเติม
