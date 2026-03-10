from ultralytics import YOLO
import os
from datetime import datetime

def main():
    run_name = datetime.now().strftime("yolo26_run_%Y%m%d_%H%M%S")
    project_dir = "yolo_runs"

    # เลือกโมเดลเริ่มต้น
    model = YOLO("yolo26n.pt")   # เริ่มจาก nano ก่อน เหมาะกับ RTX 3050 Ti 4GB

    results = model.train(
        data="dataset/data.yaml",
        epochs=15,
        imgsz=960,          # หรือ 1024 ถ้าไหว
        batch=8,            # ถ้า OOM ให้ลดเป็น 4 หรือ 2
        device=0,           # ใช้ GPU
        project=project_dir,
        name=run_name,
        pretrained=True,
        cache=False,
        workers=0,
        plots=True
    )

    print("Training done.")
    print(f"Saved in: {os.path.join(project_dir, run_name)}")

if __name__ == "__main__":
    main()