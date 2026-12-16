# Vision Model Provenance & Decode Verification

> Source repository: <https://github.com/TongjiSuperPower/sp_vision_25>  
> Verified commit: `bd9f5e798fa3c6dd3b483ae6627796afb41c608d`  
> Commit date: `2026-08-13 12:54:28 +0800`  
> Date verified: 2026-12-16

All decode behavior in `REAL/src/vision/yolo_detector.cpp` and
`REAL/src/vision/classifier.cpp` was checked line-by-line against the files
below from this exact commit. No class index or tensor layout was guessed.

Reference source files inspected:
- `tasks/auto_aim/yolos/yolov5.cpp` / `yolov5.hpp`
- `tasks/auto_aim/yolos/yolo11.cpp` / `yolo11.hpp`
- `tasks/auto_aim/armor.cpp` / `armor.hpp`
- `tasks/auto_aim/classifier.cpp` / `classifier.hpp`
- `configs/example.yaml` / `configs/standard3.yaml` / `configs/demo.yaml`

---

## 1. Copied Model Assets

All files copied byte-for-byte from the upstream `assets/` directory into
`REAL/model/vision/`.

| Local file | Upstream path | Size (bytes) | SHA256 |
| --- | --- | ---: | --- |
| `yolov5.xml` | `assets/yolov5.xml` | 349369 | `1cf9f2eb20e0312e8277ec457cfc67fb6867c4ff634d337c9c441a6aea052f8a` |
| `yolov5.bin` | `assets/yolov5.bin` | 2836140 | `aeae1db78494b631ddc1420a04714608b5dcf8bdf11f360ce503309757b1a7de` |
| `yolo11.xml` | `assets/yolo11.xml` | 709518 | `c513dea404aa704d7e4923441b4b51a0f1c3ee54186f5215a04048c297a239c0` |
| `yolo11.bin` | `assets/yolo11.bin` | 2922484 | `ace99cf0ce36a7ac5deb0d779ef0a15e952a67da9f57f6e16119e093d713963c` |
| `tiny_resnet.onnx` | `assets/tiny_resnet.onnx` | 1105322 | `9f45670da9e61f31b60c12efb08c8a7522ff56cc220c7fa9907283ce7e730179` |

Test image used by `vision_module` Test 8/9:
- Local file: `REAL/tests/data/sp_vision25_demo_frame100.jpg`
- Size: 227724 bytes, SHA256 `5f2e072a9f9d9db227bcd7a3a969984be6a859204f0e7f43ea0c9d176290721f`
- Origin: extracted frame from upstream `assets/demo/demo.avi` (Motion JPEG,
  1440x1080, 30 fps; approx. frame index 100, blue sentry armor).

---

## 2. YOLOv5 (`yolov5.xml/.bin`)

### 2.1 Model I/O (verified from IR XML and `yolov5.cpp`)

- IR input parameter: `images`, `float32`, shape `[1, 3, 640, 640]`.
- IR output: `float32`, shape `[1, 25200, 22]`.
- Runtime input is wrapped by `ov::preprocess::PrePostProcessor` exactly as
  `sp_vision_25` `YOLOV5::YOLOV5` does:
  - `input.tensor().set_element_type(ov::element::u8).set_shape({1, 640, 640, 3}).set_layout("NHWC").set_color_format(ColorFormat::BGR)`
  - `input.model().set_layout("NCHW")`
  - `input.preprocess().convert_element_type(ov::element::f32).convert_color(ColorFormat::RGB).scale(255.0)`
  - Therefore the host passes **uint8 NHWC BGR** pixels; OpenVINO converts to
    FP32 NCHW RGB and normalizes with scale 255 (equivalent to `/255.0`).

### 2.2 Preprocessing / Letterbox (verified from `yolov5.cpp::detect`)

- Input image is `cv::Mat BGR` `CV_8UC3`.
- `x_scale = 640.0 / rows`, `y_scale = 640.0 / cols`,
  `scale = min(x_scale, y_scale)`.
- `h = int(rows * scale)`, `w = int(cols * scale)` (integer truncation).
- Black canvas `cv::Mat(640, 640, CV_8UC3, Scalar(0, 0, 0))`; image resized
  directly into top-left `Rect(0, 0, w, h)`. **Padding is top-left aligned
  black, not centered**; there is no pad offset subtraction when mapping
  keypoints back (only divide by `scale`).
- Implementation matches this: top-left resize + black padding, keypoints
  divided by `scale`.

### 2.3 Output Tensor Decode (verified from `yolov5.cpp::parse`)

Output layout `[1, N=25200, A=22]` (row `r`, columns `0..21`):

| Columns | Meaning | Decode |
| --- | --- | --- |
| `0..7` | 4 keypoints × `(x, y)` | Source maps row columns into armor points in this order: `kp0=(col0,col1)`, `kp1=(col6,col7)`, `kp2=(col4,col5)`, `kp3=(col2,col3)`; then divide by `scale`. Implementation then forces clockwise `TL, TR, BR, BL` order (contract requirement). |
| `8` | objectness logit | `score = sigmoid(col8)`; skip if `score < score_threshold` |
| `9..12` | 4 color logits | argmax raw logits (no sigmoid) → `color_id` |
| `13..21` | 9 armor-number logits | argmax raw logits (no sigmoid) → `num_id` |

- Bounding box for NMS is built from min/max of the four rescaled keypoints,
  cast to `cv::Rect` (same as source).
- NMS uses `cv::dnn::NMSBoxes(boxes, confidences, score_threshold,
  nms_threshold, indices)`.
- `robot_calib.yaml` thresholds were synced to source `yolov5.hpp` constants:
  `score_threshold = 0.70`, `nms_threshold = 0.30` (kept configurable from YAML).
- Source also reads YAML `min_confidence: 0.8` and calls `check_name()`;
  `REAL` does not define a separate `min_confidence` key, so configured
  `score_threshold` is the single confidence threshold, plus the source
  `check_type()` filter is applied:
  - small: reject `ONE` and `BASE`; big: reject `TWO`, `SENTRY`, `OUTPOST`;
  - reject `NOT_ARMOR`.

### 2.4 Verified Color Index Table (`armor.cpp` YOLOV5 constructor)

| `color_id` | sp_vision color | REAL `Color` |
| :---: | --- | --- |
| 0 | blue | `Color::BLUE` (1) |
| 1 | red | `Color::RED` (0) |
| 2 | extinguish | `Color::EXTINGUISH` (2) |
| 3 | extinguish (source ternary `else`) | `Color::EXTINGUISH` (2) |

### 2.5 Verified Armor Number / Type Index Table (`armor.cpp` YOLOV5 constructor)

Source formula: `name = num_id==0 ? sentry : num_id>5 ? ArmorName(num_id) :
ArmorName(num_id-1)`; `type = num_id==1 ? big : small`.

| `num_id` | sp_vision `ArmorName` | REAL `ArmorName` | sp_vision `ArmorType` | REAL `ArmorType` |
| :---: | --- | --- | --- | --- |
| 0 | sentry | `SENTRY` (7) | small | `SMALL` (0) |
| 1 | one | `ONE` (1) | big | `BIG` (1) |
| 2 | two | `TWO` (2) | small | `SMALL` (0) |
| 3 | three | `THREE` (3) | small | `SMALL` (0) |
| 4 | four | `FOUR` (4) | small | `SMALL` (0) |
| 5 | five | `FIVE` (5) | small | `SMALL` (0) |
| 6 | outpost | `OUTPOST` (8) | small | `SMALL` (0) |
| 7 | base | `BASE` (9) | small | `SMALL` (0) |
| 8 | not_armor | `NOT_ARMOR` (0) | small | `SMALL` (0) |

Optional override: if `vision_detector.yolo.class_map` is non-empty, entries
with `id == color_id * 9 + num_id` override the built-in mapping above.

---

## 3. YOLO11 (`yolo11.xml/.bin`, optional backend)

### 3.1 Model I/O (verified from IR XML and `yolo11.cpp`)

- IR input: `images`, `float32`, `[1, 3, 640, 640]`; runtime preprocessing is
  identical to YOLOv5 (u8 NHWC BGR → f32 RGB /255, top-left black letterbox).
- IR output: `float32`, shape `[1, 50, 8400]`.
- `yolo11.cpp::parse` transposes to `[8400, 50]` and per row:
  - columns `0..3`: `cx, cy, w, h`;
  - columns `4..41` (38): class scores; `max` raw score is confidence; skip if
    `< score_threshold` (source hardcodes `0.7`, config synced to `0.70`);
  - columns `42..49`: 4 keypoints × `(x, y)`, divided by `scale`;
  - bbox `left=int((cx-0.5*w)/scale)`, `top=int((cy-0.5*h)/scale)`,
    `width=int(w/scale)`, `height=int(h/scale)`; NMS via `NMSBoxes`;
  - keypoints sorted to `TL, TR, BR, BL`.
- `class_id` (0..37) maps through `armor_properties` below. Config
  `class_map` with matching `id` overrides built-in mapping.

### 3.2 Verified 38-Class Table (`armor.hpp armor_properties`)

| id | color | name | type | id | color | name | type |
| :---: | --- | --- | --- | :---: | --- | --- | --- |
| 0 | blue | sentry | small | 19 | red | outpost | small |
| 1 | red | sentry | small | 20 | extinguish | outpost | small |
| 2 | extinguish | sentry | small | 21 | blue | base | big |
| 3 | blue | one | small | 22 | red | base | big |
| 4 | red | one | small | 23 | extinguish | base | big |
| 5 | extinguish | one | small | 24 | purple | base | big |
| 6 | blue | two | small | 25 | blue | base | small |
| 7 | red | two | small | 26 | red | base | small |
| 8 | extinguish | two | small | 27 | extinguish | base | small |
| 9 | blue | three | small | 28 | purple | base | small |
| 10 | red | three | small | 29 | blue | three | big |
| 11 | extinguish | three | small | 30 | red | three | big |
| 12 | blue | four | small | 31 | extinguish | three | big |
| 13 | red | four | small | 32 | blue | four | big |
| 14 | extinguish | four | small | 33 | red | four | big |
| 15 | blue | five | small | 34 | extinguish | four | big |
| 16 | red | five | small | 35 | blue | five | big |
| 17 | extinguish | five | small | 36 | red | five | big |
| 18 | blue | outpost | small | 37 | extinguish | five | big |

(Real `Color` names map directly: blue→BLUE, red→RED, extinguish→EXTINGUISH,
purple→PURPLE; names/types map to the same REAL enums listed in §2.4/§2.5.)

---

## 4. Tiny ResNet Classifier (`tiny_resnet.onnx`)

Verified from `tasks/auto_aim/classifier.cpp` and ONNX graph I/O:
`input [batch, 1, 32, 32] float32`, `output [batch, 9] float32`.

Preprocessing/decoding implemented in `REAL/src/vision/classifier.cpp`:
1. Input ROI BGR → grayscale (`cv::COLOR_BGR2GRAY`; source uses `armor.pattern` BGR).
2. Create black `CV_8UC1` 32×32 canvas; `scale = min(32/cols, 32/rows)`;
   `h = int(rows*scale)`, `w = int(cols*scale)`; resize into top-left
   `Rect(0,0,w,h)` — top-left aligned black padding, same as source.
3. `cv::dnn::blobFromImage(input, 1.0/255.0, cv::Size(), cv::Scalar())`
   (1-channel, no swapRB/mean), `net_.setInput` + `forward()`.
4. 9 logits → stable softmax; argmax `label_id` 0..8; output confidence = max
   probability.
5. Label mapping (source `static_cast<ArmorName>(label_id)` with sp_vision enum
   `one=0,two=1,three=2,four=3,five=4,sentry=5,outpost=6,base=7,not_armor=8`):

| `label_id` | REAL `ArmorName` |
| :---: | --- |
| 0 | `ONE` (1) |
| 1 | `TWO` (2) |
| 2 | `THREE` (3) |
| 3 | `FOUR` (4) |
| 4 | `FIVE` (5) |
| 5 | `SENTRY` (7) |
| 6 | `OUTPOST` (8) |
| 7 | `BASE` (9) |
| 8 | `NOT_ARMOR` (0) |

If `vision_detector.traditional.classifier_labels` is non-empty in
`robot_calib.yaml`, it overrides this built-in table; empty means use the
verified built-in mapping.

---

## 5. Config Sync (`REAL/configs/robot_calib.yaml`)

- `vision_detector.backend: yolo`
- `vision_detector.yolo.yolo_name: yolov5`
- `vision_detector.yolo.model_path: model/vision/yolov5.xml`
- `vision_detector.yolo.input_size_px: [640, 640]`
- `vision_detector.yolo.score_threshold: 0.70`
- `vision_detector.yolo.nms_threshold: 0.30`
- `vision_detector.traditional.classifier_model_path: model/vision/tiny_resnet.onnx`
- `vision_detector.yolo.class_map` / `traditional.classifier_labels` remain
  empty by default (built-in verified tables above are used); existing keys
  are unchanged.
