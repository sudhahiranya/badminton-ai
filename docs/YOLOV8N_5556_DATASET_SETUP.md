# RallyAI — YOLOv8n player detector (5,556 images)

## What this prepares

This setup targets the **single-class `player` object-detection dataset**. It is separate from the smaller seven-label manual footwork dataset. A one-class player dataset trains the detector to find players; it does not by itself train the six directional footwork classes.

The required split is exact:

| Split | Images | Approx. share |
|---|---:|---:|
| Train | 4,444 | 80% |
| Validation | 556 | 10% |
| Test | 556 | 10% |
| **Total** | **5,556** | **100%** |

## 1. Export the dataset

Export/download the complete badminton singles **player** dataset from Roboflow in YOLOv8 object-detection format. It must contain images and matching YOLO `.txt` annotations with class ID `0` for `player`.

The supplied project-code ZIP did not contain this complete export. It contained a 150-image version-2 sample export only. Do not create extra copies or empty placeholder images to reach 5,556.

## 2. Prepare exact split

From the RallyAI project root, activate the virtual environment, then run (replace the example source path with the actual extracted Roboflow folder):

```powershell
python .\scripts\prepare_yolov8n_player_dataset_5556.py --source ".\path\to\your\complete_player_dataset"
```

The script:
- checks for exactly 5,556 unique images;
- verifies matching YOLO labels and that every annotation belongs to class `player` (class 0);
- checks normalized box coordinates;
- rejects exact duplicate image content;
- creates a new dataset folder without modifying the source;
- writes `data.yaml`, `split_manifest.csv`, and `dataset_split_summary.json`.

Output folder:

`datasets\badminton_players_yolov8n_5556`

If the source has fewer or more than 5,556 images, the script stops and reports the actual count. Add only real, labelled source images where needed.

## 3. Train YOLOv8n

Make sure `yolov8n.pt` (the official pretrained Ultralytics Nano checkpoint) is in the project root. Then run:

```powershell
python .\scripts\train_yolov8n_player_detector_5556.py --epochs 50 --imgsz 640
```

The script automatically chooses CUDA when available, otherwise CPU. CPU training on 5,556 images can take a substantial amount of time. It saves a new run and never overwrites an existing run.

Expected output checkpoint:

`runs\detect\rallyai_yolov8n_player_5556\weights\best.pt`

A separate held-out test evaluation is written to:

`runs\detect\rallyai_yolov8n_player_5556\held_out_test_metrics.json`

## 4. Backend switch

The uploaded backend currently invokes a Roboflow workflow whose configured ID is a YOLO26n workflow and expects that workflow to return player tracking IDs and court coordinates. The new local YOLOv8n checkpoint is not automatically interchangeable with that output: ByteTrack and court homography/court-coordinate generation must also be configured for the local detector, or a new YOLOv8n-backed Roboflow workflow must be deployed.

Do not remove the current backend detector until the new YOLOv8n checkpoint and tracking/court-coordinate output are ready. The frontend patch removes the old model branding and the requested experimental caveat, but does not falsely claim that the backend has already been switched.
