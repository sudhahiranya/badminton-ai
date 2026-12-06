# RallyAI – YOLOv8n Footwork Implementation

## Target
Train YOLOv8n for these seven footwork classes:

0. Forehand front corner
1. Backhand front corner
2. Forehand side
3. Backhand side
4. Forehand back-court corner
5. Backhand back-court corner
6. Other in-court position (non-corner)

Target dataset size: 5,546 genuinely footwork-labelled images. Desired 80/10/10 counts: 4,437 train, 555 validation, 554 test.

## Important distinction
The Roboflow player export contains player bounding boxes, not seven-class footwork labels. The annotation-pool script reuses those boxes so they do not need to be redrawn, but every player box still needs a verified footwork class assigned. It does not convert `player` to a footwork class automatically.

## 1. Create annotation pool

```powershell
python .\scripts\prepare_rallyai_footwork_annotation_pool.py `
  --source "$env:USERPROFILE\Downloads\badminton-singles-players.v5-v5.yolov8" `
  --seed-footwork-dataset ".\datasets\rallyai_footwork_yolov8_v1" `
  --output ".\datasets\rallyai_footwork_annotation_pool_5546" `
  --expected-images 5546
```

The existing 181-image footwork dataset is carried over as already labelled examples. Its existing match groups are read from `manifest.csv` when available. The remaining candidate player boxes are added to the queue. The script refuses to invent or duplicate images. It also creates `match_groups_template.csv` for the final match grouping.

## 2. Assign footwork labels

```powershell
python .\scripts\annotate_rallyai_footwork_boxes.py --pool ".\datasets\rallyai_footwork_annotation_pool_5546"
```

Click a player box to select it. Keys `1`–`7` assign class IDs `0`–`6`; `TAB` selects the next player box; `X` excludes one unlabelable box; `S` saves the image; `E` excludes the image; `Q` saves a draft and quits. Resume by rerunning the same command.

Use class 6 only for a verified in-court position outside the six corner zones. Do not use it for unknown handedness, obscured players, off-court frames or uncertain views; skip those boxes or exclude the image.

## 3. Create match-separated split

Create `match_groups.csv` with columns `filename,match_group`, one row per image. Put every frame from the same match in the same `match_group`. The script refuses missing/unknown groups to avoid match leakage.

```powershell
python .\scripts\prepare_rallyai_footwork_yolov8n_5546.py `
  --pool ".\datasets\rallyai_footwork_annotation_pool_5546" `
  --match-groups ".\datasets\rallyai_footwork_annotation_pool_5546\match_groups.csv" `
  --output ".\datasets\rallyai_footwork_yolov8n_5546" `
  --expected-images 5546
```

The split keeps each match group together. Exact 4,437/555/554 counts may shift slightly if whole-match grouping makes exact counts impossible; the script reports actual counts and never splits one match across sets.

## 4. Train and evaluate

```powershell
python .\scripts\train_rallyai_yolov8n_footwork_5546.py `
  --data ".\datasets\rallyai_footwork_yolov8n_5546\data.yaml" `
  --epochs 50 --batch 4 --imgsz 640 --device cpu
```

The run is saved separately under `runs\footwork\yolov8n_footwork_5546_v1`. The script evaluates the held-out test split and saves `footwork_test_metrics.json`.

## 5. Smoke-test the trained model on the 10-second demo

```powershell
python .\scripts\test_rallyai_yolov8n_footwork_video.py `
  --weights ".\runs\footwork\yolov8n_footwork_5546_v1\weights\best.pt" `
  --source ".\video\badminton_demo_10sec.mp4"
```

Review the MP4 and CSV. This smoke test verifies the model's footwork boxes/classes before the backend replacement. It does not yet produce court-coordinate tracking IDs.

## 6. Live integration gate

## 5. Live integration gate

Do not replace the current live workflow until all of these pass:

- A trained `best.pt` exists.
- The seven class names are in the expected order.
- Held-out test evaluation completes.
- A real uploaded match video produces sensible player boxes and footwork classes.
- Tracker IDs and court-coordinate mapping remain valid.

The existing live workflow is left unchanged until this gate passes; removing it earlier would break the existing court-coordinate and tracking output path.
