#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "vision/vision_pipeline.hpp"
#include "vision/vision_types.hpp"

using namespace real_aim;      // NOLINT
using namespace real_vision;   // NOLINT

namespace {

std::string armor_name_to_string(ArmorName name) {
  switch (name) {
    case ArmorName::ONE:
      return "ONE/Hero";
    case ArmorName::TWO:
      return "TWO";
    case ArmorName::THREE:
      return "THREE/Infantry";
    case ArmorName::FOUR:
      return "FOUR";
    case ArmorName::FIVE:
      return "FIVE";
    case ArmorName::SENTRY:
      return "SENTRY";
    case ArmorName::OUTPOST:
      return "OUTPOST";
    case ArmorName::BASE:
      return "BASE";
    case ArmorName::NOT_ARMOR:
    default:
      return "NOT_ARMOR";
  }
}

std::string color_to_string(Color color) {
  switch (color) {
    case Color::RED:
      return "RED";
    case Color::BLUE:
      return "BLUE";
    case Color::PURPLE:
      return "PURPLE";
    case Color::EXTINGUISH:
    default:
      return "EXTINGUISH";
  }
}

cv::Scalar slot_color(int slot) {
  if (slot == 0) return cv::Scalar(60, 255, 60);    // green
  if (slot == 1) return cv::Scalar(60, 220, 255);   // yellow-ish
  if (slot == 2) return cv::Scalar(255, 120, 60);   // blue-ish
  return cv::Scalar(160, 160, 160);                 // candidate gray
}

void draw_overlay(const cv::Mat& bgr, const VisionFrameDebug& dbg, const VisionConfig& cfg) {
  const CameraIntrinsics& intr = cfg.camera.intrinsics;

  for (std::size_t i = 0; i < dbg.armors.size(); ++i) {
    const Armor& a = dbg.armors[i];
    const int slot = (i < dbg.slot_indices.size()) ? dbg.slot_indices[i] : -1;
    const cv::Scalar col = slot_color(slot);

    // Lightbar four points (TL, TR, BR, BL) and the original lightbar outline
    for (std::size_t k = 0; k < 4; ++k) {
      const cv::Point2f p = a.lightbar_pts_px[k];
      if (std::isfinite(p.x) && std::isfinite(p.y)) {
        cv::circle(bgr, p, 4, col, -1, cv::LINE_AA);
        cv::putText(bgr, std::to_string(k),
                    cv::Point(static_cast<int>(p.x) + 4, static_cast<int>(p.y) - 4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv::LINE_AA);
      }
    }
    std::vector<cv::Point> lb_poly;
    lb_poly.reserve(4);
    for (const auto& p : a.lightbar_pts_px) {
      if (std::isfinite(p.x) && std::isfinite(p.y)) {
        lb_poly.emplace_back(static_cast<int>(std::lround(p.x)), static_cast<int>(std::lround(p.y)));
      }
    }
    if (a.pnp_valid) {
      // Extrapolated full armor corners (normalized undistorted coords -> pixel approx)
      std::vector<cv::Point> full_poly;
      full_poly.reserve(4);
      for (int k = 0; k < 4; ++k) {
        const float nx = a.corners_norm[static_cast<std::size_t>(2 * k)];
        const float ny = a.corners_norm[static_cast<std::size_t>(2 * k + 1)];
        full_poly.emplace_back(static_cast<int>(std::lround(intr.fx * nx + intr.cx)),
                               static_cast<int>(std::lround(intr.fy * ny + intr.cy)));
      }
      if (full_poly.size() == 4) {
        cv::polylines(bgr, full_poly, true, col, 2, cv::LINE_AA);
      }
    } else if (lb_poly.size() == 4) {
      cv::polylines(bgr, lb_poly, true, cv::Scalar(80, 80, 220), 1, cv::LINE_AA);
    }

    cv::Point2f anchor = a.lightbar_pts_px[0];
    std::ostringstream oss;
    oss << (slot >= 0 ? ("SLOT " + std::to_string(slot)) : "cand")
        << " " << armor_name_to_string(a.name) << " " << color_to_string(a.color);
    if (a.pnp_valid) {
      oss << " p=(" << a.p_body_m.x() << "," << a.p_body_m.y() << "," << a.p_body_m.z() << ")"
          << " cos=" << a.cos_inc;
    } else {
      oss << " INVALID";
    }
    cv::putText(bgr, oss.str(),
                cv::Point(static_cast<int>(anchor.x) + 6, static_cast<int>(anchor.y) - 10),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv::LINE_AA);
  }

  const VisionPacket& pkt = dbg.packet;
  std::ostringstream hdr;
  hdr << "frame=" << pkt.frame_seq << " ts_ns=" << pkt.exposure_ts_ns
      << " valid=" << (pkt.has_valid_target ? 1 : 0) << " locked=" << armor_name_to_string(pkt.locked_id)
      << " epoch=" << pkt.target_epoch << " armor_size=" << pkt.armor_size
      << " cls=[" << pkt.cls_onehot[0] << "," << pkt.cls_onehot[1] << "," << pkt.cls_onehot[2] << "]"
      << " backend=" << (dbg.used_traditional_backend ? "traditional" : "yolo");
  cv::putText(bgr, hdr.str(), cv::Point(12, 26), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(240, 240, 240), 1,
              cv::LINE_AA);
}

int64_t steady_now_ns() {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
}

void print_usage(const char* prog) {
  std::cerr << "Usage: " << prog
            << " --input <image-or-video> [--output <file>] [--config <robot_calib.yaml>]"
               " [--enemy-color red|blue]\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string config_path = "configs/robot_calib.yaml";
  std::string input_path;
  std::string output_path;
  int enemy_color = -1;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_value = [&](const std::string& flag) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error("missing value for " + flag);
      }
      return argv[++i];
    };
    try {
      if (arg == "--config") {
        config_path = need_value(arg);
      } else if (arg == "--input") {
        input_path = need_value(arg);
      } else if (arg == "--output") {
        output_path = need_value(arg);
      } else if (arg == "--enemy-color" || arg == "--enemy_color") {
        const std::string c = need_value(arg);
        if (c == "red") {
          enemy_color = static_cast<int>(Color::RED);
        } else if (c == "blue") {
          enemy_color = static_cast<int>(Color::BLUE);
        } else {
          std::cerr << "Unknown enemy color: " << c << "\n";
          return 1;
        }
      } else if (arg == "-h" || arg == "--help") {
        print_usage(argv[0]);
        return 0;
      } else if (!arg.empty() && arg[0] != '-' && input_path.empty()) {
        input_path = arg;
      } else {
        std::cerr << "Unknown argument: " << arg << "\n";
        print_usage(argv[0]);
        return 1;
      }
    } catch (const std::exception& e) {
      std::cerr << e.what() << "\n";
      print_usage(argv[0]);
      return 1;
    }
  }

  if (input_path.empty()) {
    std::cerr << "--input is required\n";
    print_usage(argv[0]);
    return 1;
  }

  try {
    VisionPipeline pipeline(config_path);
    if (enemy_color >= 0) {
      pipeline.set_enemy_color(static_cast<Color>(enemy_color));
    }
    const VisionConfig& cfg = pipeline.config();

    // Try still image first, then video.
    cv::Mat image = cv::imread(input_path, cv::IMREAD_COLOR);
    if (!image.empty()) {
      if (output_path.empty()) {
        output_path = "vision_debug.png";
      }
      const VisionFrameDebug dbg = pipeline.process_frame_debug(image, steady_now_ns());
      cv::Mat canvas = image.clone();
      draw_overlay(canvas, dbg, cfg);
      if (!cv::imwrite(output_path, canvas)) {
        std::cerr << "Failed to write output image: " << output_path << "\n";
        return 1;
      }
      std::cout << "[VisionDebugViewer] image=" << input_path << " detections=" << dbg.armors.size()
                << " valid=" << (dbg.packet.has_valid_target ? 1 : 0)
                << " output=" << output_path << "\n";
      for (std::size_t i = 0; i < dbg.armors.size(); ++i) {
        const Armor& a = dbg.armors[i];
        const int slot = (i < dbg.slot_indices.size()) ? dbg.slot_indices[i] : -1;
        std::cout << "  cand " << i << " slot=" << slot << " color=" << color_to_string(a.color)
                  << " name=" << armor_name_to_string(a.name) << " valid=" << (a.pnp_valid ? 1 : 0)
                  << " p=(" << a.p_body_m.x() << "," << a.p_body_m.y() << "," << a.p_body_m.z()
                  << ") cos=" << a.cos_inc << "\n";
      }
      return 0;
    }

    cv::VideoCapture cap(input_path);
    if (!cap.isOpened()) {
      std::cerr << "Failed to open input as image or video: " << input_path << "\n";
      return 1;
    }
    if (output_path.empty()) {
      output_path = "vision_debug.mp4";
    }
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (!(fps > 1.0) || !std::isfinite(fps)) {
      fps = 30.0;
    }
    const int out_w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int out_h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    cv::VideoWriter writer(output_path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps,
                           cv::Size(std::max(1, out_w), std::max(1, out_h)));
    if (!writer.isOpened()) {
      std::cerr << "Failed to open output video writer: " << output_path << "\n";
      return 1;
    }
    cv::Mat frame;
    int64_t frames = 0;
    int64_t valid_frames = 0;
    while (cap.read(frame)) {
      if (frame.empty()) {
        break;
      }
      const VisionFrameDebug dbg = pipeline.process_frame_debug(frame, steady_now_ns());
      if (dbg.packet.has_valid_target) {
        ++valid_frames;
      }
      draw_overlay(frame, dbg, cfg);
      writer.write(frame);
      ++frames;
    }
    writer.release();
    std::cout << "[VisionDebugViewer] video=" << input_path << " frames=" << frames
              << " valid_frames=" << valid_frames << " output=" << output_path << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FATAL] " << e.what() << "\n";
    return 1;
  }
}
