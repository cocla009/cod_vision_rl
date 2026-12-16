#include "vision/yolo_detector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>

#ifdef REAL_HAVE_OPENVINO
#include <opencv2/dnn.hpp>
#include <openvino/openvino.hpp>
#endif

namespace real_vision {

using real_aim::ArmorName;
using real_aim::ArmorType;
using real_aim::Color;
using real_aim::YoloClassMapping;
using real_aim::YoloConfig;
using real_aim::VisionConfig;

struct YoloDetector::Impl {
  bool loaded = false;
#ifdef REAL_HAVE_OPENVINO
  ov::Core core;
  ov::CompiledModel compiled;
  ov::InferRequest request;
  VisionConfig config;
  std::string yolo_name;
  std::map<int, YoloClassMapping> class_map;
  cv::Mat input_image;
  int input_width = 640;
  int input_height = 640;
#endif
};

YoloDetector::YoloDetector() : impl_(new Impl()) {}

YoloDetector::~YoloDetector() = default;

bool YoloDetector::is_loaded() const {
  return impl_ && impl_->loaded;
}

#ifdef REAL_HAVE_OPENVINO

namespace {

struct ClassMapping {
  Color color = Color::EXTINGUISH;
  ArmorName name = ArmorName::NOT_ARMOR;
  ArmorType type = ArmorType::SMALL;
};

double sigmoid(double x) {
  if (x >= 0.0) {
    const double e = std::exp(-x);
    return 1.0 / (1.0 + e);
  }
  const double e = std::exp(x);
  return e / (1.0 + e);
}

// Force four keypoints clockwise TL, TR, BR, BL: split left/right by x,
// then pick top (smaller y) and bottom (larger y) per side.
std::array<cv::Point2f, 4> order_keypoints(const std::array<cv::Point2f, 4>& pts) {
  std::array<cv::Point2f, 4> sorted = pts;
  std::sort(sorted.begin(), sorted.end(), [](const cv::Point2f& a, const cv::Point2f& b) {
    if (a.x != b.x) return a.x < b.x;
    return a.y < b.y;
  });
  auto top_bottom = [](const cv::Point2f& a, const cv::Point2f& b) {
    return (a.y <= b.y) ? std::make_pair(a, b) : std::make_pair(b, a);
  };
  const auto left = top_bottom(sorted[0], sorted[1]);
  const auto right = top_bottom(sorted[2], sorted[3]);
  return {left.first, right.first, right.second, left.second};
}

int argmax_range(const float* row, std::size_t offset, std::size_t count) {
  int best_idx = -1;
  float best_val = -std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < count; ++i) {
    const float v = row[offset + i];
    if (!std::isfinite(v)) return -1;
    if (v > best_val) {
      best_val = v;
      best_idx = static_cast<int>(i);
    }
  }
  return best_idx;
}

Color yolov5_color_from_id(int color_id) {
  // Verified from sp_vision_25 tasks/auto_aim/armor.cpp (YOLOV5 constructor):
  // color_id == 0 -> blue, == 1 -> red, otherwise extinguish.
  if (color_id == 0) return Color::BLUE;
  if (color_id == 1) return Color::RED;
  return Color::EXTINGUISH;
}

ArmorName yolov5_name_from_num_id(int num_id) {
  // Verified from sp_vision_25 tasks/auto_aim/armor.cpp (YOLOV5 constructor):
  // num_id == 0 -> sentry; 1..5 -> one..five; 6 -> outpost; 7 -> base;
  // 8 -> not_armor.
  switch (num_id) {
    case 0:
      return ArmorName::SENTRY;
    case 1:
      return ArmorName::ONE;
    case 2:
      return ArmorName::TWO;
    case 3:
      return ArmorName::THREE;
    case 4:
      return ArmorName::FOUR;
    case 5:
      return ArmorName::FIVE;
    case 6:
      return ArmorName::OUTPOST;
    case 7:
      return ArmorName::BASE;
    default:
      return ArmorName::NOT_ARMOR;
  }
}

ArmorType yolov5_type_from_num_id(int num_id) {
  // Verified from sp_vision_25 tasks/auto_aim/armor.cpp:
  // num_id == 1 (hero / one) -> big, all others -> small.
  return (num_id == 1) ? ArmorType::BIG : ArmorType::SMALL;
}

const std::array<ClassMapping, 38>& yolo11_class_table() {
  // Verified from sp_vision_25 tasks/auto_aim/armor.hpp armor_properties[0..37].
  static const std::array<ClassMapping, 38> table = {{
      {Color::BLUE, ArmorName::SENTRY, ArmorType::SMALL},
      {Color::RED, ArmorName::SENTRY, ArmorType::SMALL},
      {Color::EXTINGUISH, ArmorName::SENTRY, ArmorType::SMALL},
      {Color::BLUE, ArmorName::ONE, ArmorType::SMALL},
      {Color::RED, ArmorName::ONE, ArmorType::SMALL},
      {Color::EXTINGUISH, ArmorName::ONE, ArmorType::SMALL},
      {Color::BLUE, ArmorName::TWO, ArmorType::SMALL},
      {Color::RED, ArmorName::TWO, ArmorType::SMALL},
      {Color::EXTINGUISH, ArmorName::TWO, ArmorType::SMALL},
      {Color::BLUE, ArmorName::THREE, ArmorType::SMALL},
      {Color::RED, ArmorName::THREE, ArmorType::SMALL},
      {Color::EXTINGUISH, ArmorName::THREE, ArmorType::SMALL},
      {Color::BLUE, ArmorName::FOUR, ArmorType::SMALL},
      {Color::RED, ArmorName::FOUR, ArmorType::SMALL},
      {Color::EXTINGUISH, ArmorName::FOUR, ArmorType::SMALL},
      {Color::BLUE, ArmorName::FIVE, ArmorType::SMALL},
      {Color::RED, ArmorName::FIVE, ArmorType::SMALL},
      {Color::EXTINGUISH, ArmorName::FIVE, ArmorType::SMALL},
      {Color::BLUE, ArmorName::OUTPOST, ArmorType::SMALL},
      {Color::RED, ArmorName::OUTPOST, ArmorType::SMALL},
      {Color::EXTINGUISH, ArmorName::OUTPOST, ArmorType::SMALL},
      {Color::BLUE, ArmorName::BASE, ArmorType::BIG},
      {Color::RED, ArmorName::BASE, ArmorType::BIG},
      {Color::EXTINGUISH, ArmorName::BASE, ArmorType::BIG},
      {Color::PURPLE, ArmorName::BASE, ArmorType::BIG},
      {Color::BLUE, ArmorName::BASE, ArmorType::SMALL},
      {Color::RED, ArmorName::BASE, ArmorType::SMALL},
      {Color::EXTINGUISH, ArmorName::BASE, ArmorType::SMALL},
      {Color::PURPLE, ArmorName::BASE, ArmorType::SMALL},
      {Color::BLUE, ArmorName::THREE, ArmorType::BIG},
      {Color::RED, ArmorName::THREE, ArmorType::BIG},
      {Color::EXTINGUISH, ArmorName::THREE, ArmorType::BIG},
      {Color::BLUE, ArmorName::FOUR, ArmorType::BIG},
      {Color::RED, ArmorName::FOUR, ArmorType::BIG},
      {Color::EXTINGUISH, ArmorName::FOUR, ArmorType::BIG},
      {Color::BLUE, ArmorName::FIVE, ArmorType::BIG},
      {Color::RED, ArmorName::FIVE, ArmorType::BIG},
      {Color::EXTINGUISH, ArmorName::FIVE, ArmorType::BIG},
  }};
  return table;
}

bool check_type(ArmorType type, ArmorName name) {
  // Verified from sp_vision_25 tasks/auto_aim/yolos/yolov5.cpp check_type().
  if (type == ArmorType::SMALL) {
    return name != ArmorName::ONE && name != ArmorName::BASE;
  }
  return name != ArmorName::TWO && name != ArmorName::SENTRY &&
         name != ArmorName::OUTPOST;
}

struct RawDet {
  cv::Rect box;
  float score = 0.0f;
  std::array<cv::Point2f, 4> kpts{};
  ClassMapping cls;
};

std::vector<Armor> decode_yolov5(const float* data, const ov::Shape& shape, double scale,
                                 const YoloConfig& ycfg,
                                 const std::map<int, YoloClassMapping>& class_map) {
  std::vector<Armor> armors;
  if (data == nullptr || shape.size() != 3 || shape[0] != 1 || shape[2] < 22) {
    return armors;
  }
  const std::size_t n_boxes = shape[1];
  const std::size_t attrs = shape[2];
  const double score_threshold = ycfg.score_threshold;
  const float nms_threshold = static_cast<float>(ycfg.nms_threshold);
  if (!(scale > 0.0)) return armors;

  std::vector<cv::Rect> boxes;
  std::vector<float> confidences;
  std::vector<RawDet> raws;
  boxes.reserve(64);
  confidences.reserve(64);
  raws.reserve(64);

  for (std::size_t r = 0; r < n_boxes; ++r) {
    const float* row = data + r * attrs;
    const float raw_score = row[8];
    if (!std::isfinite(raw_score)) continue;
    const double score = sigmoid(static_cast<double>(raw_score));
    if (!std::isfinite(score) || score < score_threshold) continue;

    const int color_id = argmax_range(row, 9, 4);
    const int num_id = argmax_range(row, 13, 9);
    if (color_id < 0 || num_id < 0) continue;

    // Keypoint column mapping verified from sp_vision_25
    // tasks/auto_aim/yolos/yolov5.cpp parse():
    // output row columns are: (0,1), (2,3), (4,5), (6,7) for 4 keypoints;
    // source orders them TL=(0,1), TR=(6,7), BR=(4,5), BL=(2,3).
    const std::array<cv::Point2f, 4> source_kpts = {
        cv::Point2f(static_cast<float>(row[0] / scale), static_cast<float>(row[1] / scale)),
        cv::Point2f(static_cast<float>(row[6] / scale), static_cast<float>(row[7] / scale)),
        cv::Point2f(static_cast<float>(row[4] / scale), static_cast<float>(row[5] / scale)),
        cv::Point2f(static_cast<float>(row[2] / scale), static_cast<float>(row[3] / scale)),
    };
    bool finite = true;
    for (const auto& p : source_kpts) {
      if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
        finite = false;
        break;
      }
    }
    if (!finite) continue;
    const std::array<cv::Point2f, 4> kpts = order_keypoints(source_kpts);

    float min_x = kpts[0].x;
    float max_x = kpts[0].x;
    float min_y = kpts[0].y;
    float max_y = kpts[0].y;
    for (std::size_t i = 1; i < 4; ++i) {
      min_x = std::min(min_x, kpts[i].x);
      max_x = std::max(max_x, kpts[i].x);
      min_y = std::min(min_y, kpts[i].y);
      max_y = std::max(max_y, kpts[i].y);
    }
    const cv::Rect box(static_cast<int>(min_x), static_cast<int>(min_y),
                       static_cast<int>(max_x - min_x), static_cast<int>(max_y - min_y));

    ClassMapping cls;
    cls.color = yolov5_color_from_id(color_id);
    cls.name = yolov5_name_from_num_id(num_id);
    cls.type = yolov5_type_from_num_id(num_id);
    // Optional config override keyed by combined color_id * 9 + num_id.
    const auto it = class_map.find(color_id * 9 + num_id);
    if (it != class_map.end()) {
      cls.color = it->second.color;
      cls.name = it->second.name;
      cls.type = it->second.type;
    }

    RawDet det;
    det.box = box;
    det.score = static_cast<float>(score);
    det.kpts = kpts;
    det.cls = cls;
    boxes.push_back(box);
    confidences.push_back(det.score);
    raws.push_back(det);
  }

  if (raws.empty()) return armors;
  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, static_cast<float>(score_threshold), nms_threshold,
                    indices);
  for (const int i : indices) {
    if (i < 0 || static_cast<std::size_t>(i) >= raws.size()) continue;
    const RawDet& det = raws[static_cast<std::size_t>(i)];
    if (det.cls.name == ArmorName::NOT_ARMOR) continue;
    if (!check_type(det.cls.type, det.cls.name)) continue;
    Armor a;
    a.color = det.cls.color;
    a.type = det.cls.type;
    a.name = det.cls.name;
    a.confidence = det.score;
    a.lightbar_pts_px = det.kpts;
    armors.push_back(a);
  }
  return armors;
}

std::vector<Armor> decode_yolo11(const float* data, const ov::Shape& shape, double scale,
                                 const YoloConfig& ycfg,
                                 const std::map<int, YoloClassMapping>& class_map) {
  std::vector<Armor> armors;
  constexpr std::size_t kClassNum = 38;
  constexpr std::size_t kAttrs = 50;
  if (data == nullptr || shape.size() != 3 || shape[0] != 1 || shape[1] < kAttrs) {
    return armors;
  }
  const std::size_t attrs = shape[1];
  const std::size_t n_boxes = shape[2];
  if (!(scale > 0.0) || attrs < kAttrs) return armors;

  const double score_threshold = ycfg.score_threshold;
  const float nms_threshold = static_cast<float>(ycfg.nms_threshold);
  const auto& table = yolo11_class_table();

  auto at = [&](std::size_t col, std::size_t row) -> float {
    return data[col * n_boxes + row];
  };

  std::vector<cv::Rect> boxes;
  std::vector<float> confidences;
  std::vector<RawDet> raws;
  boxes.reserve(64);
  confidences.reserve(64);
  raws.reserve(64);

  for (std::size_t r = 0; r < n_boxes; ++r) {
    const float x = at(0, r);
    const float y = at(1, r);
    const float w = at(2, r);
    const float h = at(3, r);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(w) || !std::isfinite(h)) {
      continue;
    }
    int best_cls = -1;
    float score = -std::numeric_limits<float>::infinity();
    bool scores_finite = true;
    for (std::size_t c = 0; c < kClassNum; ++c) {
      const float v = at(4 + c, r);
      if (!std::isfinite(v)) {
        scores_finite = false;
        break;
      }
      if (v > score) {
        score = v;
        best_cls = static_cast<int>(c);
      }
    }
    if (!scores_finite || best_cls < 0) continue;
    if (static_cast<double>(score) < score_threshold) continue;

    const int left = static_cast<int>((x - 0.5f * w) / static_cast<float>(scale));
    const int top = static_cast<int>((y - 0.5f * h) / static_cast<float>(scale));
    const int width = static_cast<int>(w / static_cast<float>(scale));
    const int height = static_cast<int>(h / static_cast<float>(scale));
    if (width <= 0 || height <= 0) continue;

    std::array<cv::Point2f, 4> raw_kpts{};
    bool finite = true;
    for (std::size_t i = 0; i < 4; ++i) {
      const float kx = at(4 + kClassNum + i * 2, r) / static_cast<float>(scale);
      const float ky = at(4 + kClassNum + i * 2 + 1, r) / static_cast<float>(scale);
      if (!std::isfinite(kx) || !std::isfinite(ky)) {
        finite = false;
        break;
      }
      raw_kpts[i] = cv::Point2f(kx, ky);
    }
    if (!finite) continue;
    const std::array<cv::Point2f, 4> kpts = order_keypoints(raw_kpts);

    ClassMapping cls;
    const auto override_it = class_map.find(best_cls);
    if (override_it != class_map.end()) {
      cls.color = override_it->second.color;
      cls.name = override_it->second.name;
      cls.type = override_it->second.type;
    } else {
      cls = table[static_cast<std::size_t>(best_cls)];
    }

    RawDet det;
    det.box = cv::Rect(left, top, width, height);
    det.score = score;
    det.kpts = kpts;
    det.cls = cls;
    boxes.push_back(det.box);
    confidences.push_back(score);
    raws.push_back(det);
  }

  if (raws.empty()) return armors;
  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, static_cast<float>(score_threshold), nms_threshold,
                    indices);
  for (const int i : indices) {
    if (i < 0 || static_cast<std::size_t>(i) >= raws.size()) continue;
    const RawDet& det = raws[static_cast<std::size_t>(i)];
    if (det.cls.name == ArmorName::NOT_ARMOR) continue;
    if (!check_type(det.cls.type, det.cls.name)) continue;
    Armor a;
    a.color = det.cls.color;
    a.type = det.cls.type;
    a.name = det.cls.name;
    a.confidence = det.score;
    a.lightbar_pts_px = det.kpts;
    armors.push_back(a);
  }
  return armors;
}

}  // namespace

bool YoloDetector::load(const VisionConfig& config, std::string* error_msg) {
  impl_->loaded = false;
  std::string err;
  if (!error_msg) {
    error_msg = &err;
  }
  const YoloConfig& ycfg = config.detector.yolo;
  if (ycfg.yolo_name != "yolov5" && ycfg.yolo_name != "yolo11") {
    *error_msg = "unsupported vision_detector.yolo.yolo_name: '" + ycfg.yolo_name +
                 "' (supported: yolov5, yolo11)";
    return false;
  }
  const std::string model_path = config.resolve_path(ycfg.model_path);
  std::error_code ec;
  if (!std::filesystem::exists(model_path, ec)) {
    *error_msg = "YOLO model not found: " + model_path;
    return false;
  }
  if (ycfg.input_width <= 0 || ycfg.input_height <= 0) {
    *error_msg = "invalid YOLO input size";
    return false;
  }
  try {
    impl_->config = config;
    impl_->yolo_name = ycfg.yolo_name;
    impl_->input_width = ycfg.input_width;
    impl_->input_height = ycfg.input_height;
    impl_->class_map.clear();
    for (const auto& m : ycfg.class_map) {
      impl_->class_map[m.class_id] = m;
    }

    auto core = ov::Core();
    std::shared_ptr<ov::Model> model = core.read_model(model_path);
    ov::preprocess::PrePostProcessor ppp(model);
    auto& input = ppp.input();
    // Verified against sp_vision_25 tasks/auto_aim/yolos/yolov5.cpp and
    // yolo11.cpp: u8 NHWC BGR tensor -> convert f32 -> RGB -> scale 255.
    input.tensor()
        .set_element_type(ov::element::u8)
        .set_shape({1, ycfg.input_height, ycfg.input_width, 3})
        .set_layout("NHWC")
        .set_color_format(ov::preprocess::ColorFormat::BGR);
    input.model().set_layout("NCHW");
    input.preprocess()
        .convert_element_type(ov::element::f32)
        .convert_color(ov::preprocess::ColorFormat::RGB)
        .scale(255.0);
    model = ppp.build();

    impl_->core = std::move(core);
    impl_->compiled = impl_->core.compile_model(
        model, ycfg.device, ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
    impl_->request = impl_->compiled.create_infer_request();
    impl_->input_image =
        cv::Mat(ycfg.input_height, ycfg.input_width, CV_8UC3, cv::Scalar(0, 0, 0));
    impl_->loaded = true;
    return true;
  } catch (const std::exception& e) {
    *error_msg = std::string("OpenVINO YOLO load failed: ") + e.what();
    impl_->loaded = false;
    return false;
  }
}

std::vector<Armor> YoloDetector::detect(const cv::Mat& bgr) {
  std::vector<Armor> armors;
  if (!impl_->loaded || bgr.empty()) {
    return armors;
  }
  cv::Mat bgr3;
  if (bgr.channels() == 3) {
    bgr3 = bgr;
  } else if (bgr.channels() == 4) {
    cv::cvtColor(bgr, bgr3, cv::COLOR_BGRA2BGR);
  } else if (bgr.channels() == 1) {
    cv::cvtColor(bgr, bgr3, cv::COLOR_GRAY2BGR);
  } else {
    return armors;
  }

  const int src_w = bgr3.cols;
  const int src_h = bgr3.rows;
  const int in_w = impl_->input_width;
  const int in_h = impl_->input_height;
  const double scale = std::min(static_cast<double>(in_h) / static_cast<double>(src_h),
                                static_cast<double>(in_w) / static_cast<double>(src_w));
  const int new_h = static_cast<int>(static_cast<double>(src_h) * scale);
  const int new_w = static_cast<int>(static_cast<double>(src_w) * scale);
  if (new_w <= 0 || new_h <= 0 || !(scale > 0.0)) {
    return armors;
  }

  try {
    // Verified against sp_vision_25 yolov5.cpp / yolo11.cpp: top-left aligned
    // resize on a pure black canvas (no centered padding, no pad subtraction).
    impl_->input_image.setTo(cv::Scalar(0, 0, 0));
    cv::resize(bgr3, impl_->input_image(cv::Rect(0, 0, new_w, new_h)),
               cv::Size(new_w, new_h));
    const ov::Shape input_shape = {1, static_cast<std::size_t>(in_h),
                                   static_cast<std::size_t>(in_w), 3};
    ov::Tensor input_tensor(ov::element::u8, input_shape, impl_->input_image.data);
    impl_->request.set_input_tensor(input_tensor);
    impl_->request.infer();
    ov::Tensor output = impl_->request.get_output_tensor(0);
    if (output.get_element_type() != ov::element::f32) {
      return armors;
    }
    const float* data = output.data<float>();
    if (impl_->yolo_name == "yolov5") {
      return decode_yolov5(data, output.get_shape(), scale, impl_->config.detector.yolo,
                           impl_->class_map);
    }
    if (impl_->yolo_name == "yolo11") {
      return decode_yolo11(data, output.get_shape(), scale, impl_->config.detector.yolo,
                           impl_->class_map);
    }
  } catch (const std::exception&) {
    armors.clear();
  }
  return armors;
}

#else  // !REAL_HAVE_OPENVINO

bool YoloDetector::load(const VisionConfig& config, std::string* error_msg) {
  (void)config;
  if (error_msg) {
    *error_msg = "built without OpenVINO runtime (REAL_HAVE_OPENVINO not defined)";
  }
  impl_->loaded = false;
  return false;
}

std::vector<Armor> YoloDetector::detect(const cv::Mat& bgr) {
  (void)bgr;
  return {};
}

#endif  // REAL_HAVE_OPENVINO

}  // namespace real_vision
