ASSIGNMENT 2 - Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned
Course: AI 375 Computer Vision
Student: Amna (F2023376429), Section A2
GitHub: https://github.com/amnadev01-sys/cv-assignment2-yolov8.git

1. DATASET
   VisDrone2019-DET (https://github.com/VisDrone/VisDrone-Dataset), 10 classes: pedestrian, people, bicycle, car, van,
   truck, tricycle, awning-tricycle, bus, motor. Downloaded with the Ultralytics 'VisDrone.yaml' (official VisDrone files on GitHub).
   Split sizes: train subset = 2500 images (random sample of the 6471 training images, seed 42);
   validation = 548 images (full val set, used to monitor training and pick best.pt);
   test = 1610 images (full VisDrone2019-DET-test-dev, never used for training).

2. PREPROCESSING
   - VisDrone annotations converted to YOLO text format (ignored regions removed) by Ultralytics.
   - Images letterbox-resized to 640x640 by YOLO for BOTH models (same resolution).
   - Training augmentation: Ultralytics defaults (mosaic, flip, HSV colour, scale).
   - Baseline fairness step: the pretrained model has 80 COCO classes, so test labels were mapped to COCO classes:
     pedestrian+people->person, bicycle->bicycle, car+van->car, truck->truck, bus->bus, motor->motorcycle; tricycle and
     awning-tricycle have no COCO class and were left out for the baseline.

3. EXECUTION ENVIRONMENT
   Google Colab, GPU: Tesla T4, Python 3.13.18, PyTorch 2.14.1+cu130, Ultralytics 8.4.250.

4. REQUIRED LIBRARIES
   ultralytics==8.4.250, torch==2.14.1+cu130, opencv-python==4.14.0, numpy==2.4.6,
   pandas==2.2.3, matplotlib==3.10.0, pyyaml, python-docx

5. RANDOM SEED: 42 (subset sampling, sample-image selection and training)

6. TRAINING CONFIGURATION (fine-tuned model)
   Model yolov8n.pt (pretrained COCO weights as start) | epochs 25 | batch 16 | image size 640 |
   optimizer AdamW | initial learning rate 0.001 | cache=ram | best.pt chosen on the validation set.
   Full list of parameters: training_config.yaml

7. HOW TO REPRODUCE
   a) Open the notebook in Google Colab, set Runtime -> T4 GPU.
   b) Put your GitHub link in the SETTINGS cell. c) Run all cells from top to bottom (Shift+Enter).
   d) The notebook downloads VisDrone, evaluates the baseline, fine-tunes YOLOv8, evaluates on the same test set,
      makes tables/graphs/sample images, the demo video and this README.
   To use the trained model only:  from ultralytics import YOLO; YOLO("best.pt").predict("image.jpg")

8. FILES
   best.pt, training_config.yaml, training_results.csv, comparison_table.csv, extra_analysis.csv, confidence_comparison.csv,
   graph_*.png, sample_grid.png, sample_results/, demo_video.mp4, Technical_Report.docx, README.txt, notebook (.ipynb)