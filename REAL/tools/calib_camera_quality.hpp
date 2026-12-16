#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

// GUI-free chessboard frame quality assessment shared by calib_camera capture
// mode and offline tools_module tests. Only core/imgproc/calib3d OpenCV modules
// are used here; no window/GUI backend dependency.
enum class FrameQualityGrade : uint8_t {
  POOR = 0,
  MEDIUM = 1,
  EXCELLENT = 2,
};

struct SavedBoardSample {
  double cx_norm = 0.5;
  double cy_norm = 0.5;
  double area_ratio = 0.0;
  double skew = 0.0;
};

struct FrameQualityResult {
  bool found = false;
  FrameQualityGrade grade = FrameQualityGrade::POOR;
  bool can_save = false;
  std::vector<cv::Point2f> corners;
  double sharpness = 0.0;
  double area_ratio = 0.0;
  double min_margin_ratio = 0.0;
  double skew = 0.0;
  double novelty_dist = 1.0;
  int grid_cell = -1;
  bool is_new_grid_cell = false;
  std::string reason;
  SavedBoardSample sample{};
  // Pattern size stored for HUD cv::drawChessboardCorners rendering.
  int board_cols = 0;
  int board_rows = 0;
};

FrameQualityResult evaluate_chessboard_frame(
    const cv::Mat& bgr, const cv::Size& board_size,
    const std::vector<SavedBoardSample>& history = {},
    bool fast_live_mode = false);

FrameQualityResult evaluate_chessboard_frame(
    const cv::Mat& bgr, int inner_cols, int inner_rows,
    const std::vector<SavedBoardSample>& history = {},
    bool fast_live_mode = false);

// Draws corner overlay, ASCII status/metrics top bar, 3x3 coverage grid,
// Saved k/target and key hints. Keeps canvas dimensions unchanged.
void draw_capture_hud(cv::Mat& canvas, const FrameQualityResult& q, int saved_count,
                      int target_count, const std::array<int, 9>& grid_counts,
                      const std::string& status_banner);
