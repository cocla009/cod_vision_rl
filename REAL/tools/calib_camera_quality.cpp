#include "calib_camera_quality.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace {

constexpr double kSharpMin = 40.0;
constexpr double kSharpGood = 120.0;
constexpr double kAreaMin = 0.05;
constexpr double kAreaGoodMin = 0.10;
constexpr double kAreaGoodMax = 0.55;
constexpr double kAreaMax = 0.75;
constexpr double kMarginMin = 0.015;
constexpr double kMarginGood = 0.03;
constexpr double kDuplicateDist = 0.14;
constexpr double kNovelDist = 0.30;
constexpr double kSkewGood = 0.08;

double point_distance(const cv::Point2f& a, const cv::Point2f& b) {
  const double dx = static_cast<double>(a.x) - static_cast<double>(b.x);
  const double dy = static_cast<double>(a.y) - static_cast<double>(b.y);
  return std::sqrt(dx * dx + dy * dy);
}

std::array<cv::Point2f, 4> extract_outer_quad(const std::vector<cv::Point2f>& corners,
                                              int cols, int rows) {
  std::array<cv::Point2f, 4> quad{};
  if (corners.empty() || cols < 2 || rows < 2 ||
      corners.size() < static_cast<std::size_t>(cols * rows)) {
    for (std::size_t i = 0; i < 4 && i < corners.size(); ++i) {
      quad[i] = corners[i];
    }
    return quad;
  }
  const std::size_t n = static_cast<std::size_t>(cols * rows);
  quad = {corners[0], corners[static_cast<std::size_t>(cols - 1)],
          corners[n - 1], corners[static_cast<std::size_t>((rows - 1) * cols)]};

  cv::Point2f center(0.0f, 0.0f);
  for (const auto& p : quad) center += p;
  center *= 0.25f;
  std::sort(quad.begin(), quad.end(), [&](const cv::Point2f& a, const cv::Point2f& b) {
    return std::atan2(static_cast<double>(a.y - center.y),
                      static_cast<double>(a.x - center.x)) <
           std::atan2(static_cast<double>(b.y - center.y),
                      static_cast<double>(b.x - center.x));
  });
  std::size_t tl_idx = 0;
  double best_sum = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < 4; ++i) {
    const double s = static_cast<double>(quad[i].x) + static_cast<double>(quad[i].y);
    if (s < best_sum) {
      best_sum = s;
      tl_idx = i;
    }
  }
  std::array<cv::Point2f, 4> ordered{};
  for (std::size_t i = 0; i < 4; ++i) {
    ordered[i] = quad[(tl_idx + i) % 4];
  }
  return ordered;
}

int cell_from_norm(double cx_norm, double cy_norm) {
  const int col = std::clamp(static_cast<int>(std::floor(cx_norm * 3.0)), 0, 2);
  const int row = std::clamp(static_cast<int>(std::floor(cy_norm * 3.0)), 0, 2);
  return row * 3 + col;
}

std::string ascii_safe(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    if (c >= 32 && c <= 126) {
      out.push_back(static_cast<char>(c));
    } else {
      out.push_back('?');
    }
  }
  return out;
}

}  // namespace

FrameQualityResult evaluate_chessboard_frame(
    const cv::Mat& bgr, int inner_cols, int inner_rows,
    const std::vector<SavedBoardSample>& history, bool fast_live_mode) {
  return evaluate_chessboard_frame(bgr, cv::Size(inner_cols, inner_rows), history,
                                   fast_live_mode);
}

FrameQualityResult evaluate_chessboard_frame(
    const cv::Mat& bgr, const cv::Size& board_size,
    const std::vector<SavedBoardSample>& history, bool fast_live_mode) {
  FrameQualityResult result{};
  result.board_cols = board_size.width;
  result.board_rows = board_size.height;

  auto fail_no_board = [&]() {
    result.found = false;
    result.grade = FrameQualityGrade::POOR;
    result.can_save = false;
    result.reason = "NO_BOARD";
    result.novelty_dist = 1.0;
    result.grid_cell = -1;
    result.is_new_grid_cell = false;
    return result;
  };

  if (bgr.empty() || board_size.width < 2 || board_size.height < 2) {
    return fail_no_board();
  }

  cv::Mat gray;
  if (bgr.channels() == 3) {
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  } else if (bgr.channels() == 4) {
    cv::cvtColor(bgr, gray, cv::COLOR_BGRA2GRAY);
  } else if (bgr.channels() == 1) {
    gray = bgr;
  } else {
    return fail_no_board();
  }

  std::vector<cv::Point2f> corners;
  const int flags_fast = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE |
                         cv::CALIB_CB_FAST_CHECK;
  const int flags_fallback = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE;
  bool found = false;
  if (fast_live_mode) {
    cv::Mat detect_gray;
    double scale = 1.0;
    if (gray.cols > 640) {
      scale = 640.0 / static_cast<double>(gray.cols);
      cv::resize(gray, detect_gray, cv::Size(), scale, scale, cv::INTER_AREA);
    } else {
      detect_gray = gray;
    }
    // Live mode: only one FAST_CHECK detection pass, never fall back to the
    // slow full-resolution search that can stall the GUI loop.
    found = cv::findChessboardCorners(detect_gray, board_size, corners, flags_fast);
    if (!found ||
        static_cast<int>(corners.size()) != board_size.width * board_size.height) {
      return fail_no_board();
    }
    if (scale < 1.0) {
      const float inv_scale = static_cast<float>(1.0 / scale);
      for (auto& p : corners) {
        p.x *= inv_scale;
        p.y *= inv_scale;
      }
    }
  } else {
    found = cv::findChessboardCorners(gray, board_size, corners, flags_fast);
    if (!found) {
      found = cv::findChessboardCorners(gray, board_size, corners, flags_fallback);
    }
    if (!found ||
        static_cast<int>(corners.size()) != board_size.width * board_size.height) {
      return fail_no_board();
    }
  }
  cv::cornerSubPix(
      gray, corners, cv::Size(11, 11), cv::Size(-1, -1),
      cv::TermCriteria(cv::TermCriteria::EPS | cv::TermCriteria::COUNT, 30, 0.001));

  result.found = true;
  result.corners = corners;

  const int img_w = gray.cols;
  const int img_h = gray.rows;
  const double img_area = static_cast<double>(img_w) * static_cast<double>(img_h);
  const double min_side = static_cast<double>(std::min(img_w, img_h));

  const std::array<cv::Point2f, 4> quad =
      extract_outer_quad(corners, board_size.width, board_size.height);

  // Sharpness: variance of Laplacian inside the corner bounding ROI.
  {
    cv::Rect roi = cv::boundingRect(corners);
    const cv::Rect bounds(0, 0, img_w, img_h);
    roi &= bounds;
    if (roi.width >= 2 && roi.height >= 2) {
      cv::Mat lap;
      cv::Laplacian(gray(roi), lap, CV_64F);
      cv::Scalar mean;
      cv::Scalar stddev;
      cv::meanStdDev(lap, mean, stddev);
      result.sharpness = stddev[0] * stddev[0];
    } else {
      result.sharpness = 0.0;
    }
  }

  // Area ratio of the outer quadrilateral.
  {
    double area2 = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
      const cv::Point2f& a = quad[i];
      const cv::Point2f& b = quad[(i + 1) % 4];
      area2 += static_cast<double>(a.x) * static_cast<double>(b.y) -
               static_cast<double>(b.x) * static_cast<double>(a.y);
    }
    const double area = 0.5 * std::fabs(area2);
    result.area_ratio = (img_area > 0.0) ? (area / img_area) : 0.0;
  }

  // Minimum margin to image border over all detected corners.
  {
    float min_x = corners.front().x;
    float max_x = corners.front().x;
    float min_y = corners.front().y;
    float max_y = corners.front().y;
    for (const auto& p : corners) {
      min_x = std::min(min_x, p.x);
      max_x = std::max(max_x, p.x);
      min_y = std::min(min_y, p.y);
      max_y = std::max(max_y, p.y);
    }
    const double margin = std::min(
        {static_cast<double>(min_x), static_cast<double>(min_y),
         static_cast<double>(img_w - 1) - static_cast<double>(max_x),
         static_cast<double>(img_h - 1) - static_cast<double>(max_y)});
    result.min_margin_ratio = (min_side > 0.0) ? (margin / min_side) : 0.0;
  }

  // Perspective/skew metric from opposite edge ratios.
  {
    const double top = point_distance(quad[0], quad[1]);
    const double bottom = point_distance(quad[3], quad[2]);
    const double left = point_distance(quad[0], quad[3]);
    const double right = point_distance(quad[1], quad[2]);
    const double top_ratio = std::fabs(top / std::max(bottom, 1e-6) - 1.0);
    const double side_ratio = std::fabs(left / std::max(right, 1e-6) - 1.0);
    result.skew = top_ratio + side_ratio;
    if (!std::isfinite(result.skew)) result.skew = 0.0;
  }

  // Normalized board sample (centroid of outer quad).
  {
    cv::Point2f center(0.0f, 0.0f);
    for (const auto& p : quad) center += p;
    center *= 0.25f;
    result.sample.cx_norm =
        std::clamp(static_cast<double>(center.x) / static_cast<double>(img_w), 0.0, 1.0);
    result.sample.cy_norm =
        std::clamp(static_cast<double>(center.y) / static_cast<double>(img_h), 0.0, 1.0);
    result.sample.area_ratio = result.area_ratio;
    result.sample.skew = result.skew;
  }

  result.grid_cell = cell_from_norm(result.sample.cx_norm, result.sample.cy_norm);
  result.is_new_grid_cell = true;
  for (const auto& h : history) {
    if (cell_from_norm(h.cx_norm, h.cy_norm) == result.grid_cell) {
      result.is_new_grid_cell = false;
      break;
    }
  }

  // Novelty distance to history pool.
  if (history.empty()) {
    result.novelty_dist = 1.0;
  } else {
    double min_dist = std::numeric_limits<double>::infinity();
    for (const auto& h : history) {
      const double dx = 2.0 * (result.sample.cx_norm - h.cx_norm);
      const double dy = 2.0 * (result.sample.cy_norm - h.cy_norm);
      const double da = 3.0 * (result.sample.area_ratio - h.area_ratio);
      const double ds = 2.0 * (result.sample.skew - h.skew);
      const double dist = std::sqrt(dx * dx + dy * dy + da * da + ds * ds);
      min_dist = std::min(min_dist, dist);
    }
    result.novelty_dist = std::isfinite(min_dist) ? min_dist : 1.0;
  }

  // Hard rejection rules (objective priority order).
  if (result.sharpness < kSharpMin) {
    result.grade = FrameQualityGrade::POOR;
    result.can_save = false;
    result.reason = "BLURRY";
  } else if (result.area_ratio < kAreaMin) {
    result.grade = FrameQualityGrade::POOR;
    result.can_save = false;
    result.reason = "TOO_SMALL";
  } else if (result.area_ratio > kAreaMax || result.min_margin_ratio < kMarginMin) {
    result.grade = FrameQualityGrade::POOR;
    result.can_save = false;
    result.reason = "EDGE_CLIP";
  } else if (result.novelty_dist < kDuplicateDist) {
    result.grade = FrameQualityGrade::POOR;
    result.can_save = false;
    result.reason = "DUPLICATE";
  } else {
    const bool ideal = result.sharpness >= kSharpGood &&
                       result.area_ratio >= kAreaGoodMin &&
                       result.area_ratio <= kAreaGoodMax &&
                       result.min_margin_ratio >= kMarginGood;
    const bool variety = result.novelty_dist >= kNovelDist || result.is_new_grid_cell ||
                         result.skew >= kSkewGood;
    result.grade = (ideal && variety) ? FrameQualityGrade::EXCELLENT
                                      : FrameQualityGrade::MEDIUM;
    result.can_save = true;
    result.reason = "OK";
  }
  return result;
}

void draw_capture_hud(cv::Mat& canvas, const FrameQualityResult& q, int saved_count,
                      int target_count, const std::array<int, 9>& grid_counts,
                      const std::string& status_banner) {
  if (canvas.empty()) return;

  cv::Mat bgr;
  const int channels = canvas.channels();
  if (channels == 3) {
    bgr = canvas;
  } else if (channels == 1) {
    cv::cvtColor(canvas, bgr, cv::COLOR_GRAY2BGR);
  } else if (channels == 4) {
    cv::cvtColor(canvas, bgr, cv::COLOR_BGRA2BGR);
  } else {
    return;
  }

  if (q.found && !q.corners.empty()) {
    if (q.board_cols > 0 && q.board_rows > 0 &&
        q.corners.size() ==
            static_cast<std::size_t>(q.board_cols) * static_cast<std::size_t>(q.board_rows)) {
      cv::drawChessboardCorners(bgr, cv::Size(q.board_cols, q.board_rows), q.corners, true);
    } else {
      std::vector<cv::Point> pts;
      pts.reserve(q.corners.size());
      for (const auto& p : q.corners) {
        pts.emplace_back(static_cast<int>(std::lround(p.x)),
                         static_cast<int>(std::lround(p.y)));
      }
      if (pts.size() >= 2) {
        cv::polylines(bgr, pts, false, cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
      }
    }
  }

  const int top_h = std::min(bgr.rows, 104);
  cv::Scalar tint_color(0, 0, 200);  // POOR red
  if (q.grade == FrameQualityGrade::EXCELLENT) {
    tint_color = cv::Scalar(0, 150, 0);
  } else if (q.grade == FrameQualityGrade::MEDIUM) {
    tint_color = cv::Scalar(0, 200, 230);
  }
  if (top_h > 0) {
    const cv::Rect top_rect(0, 0, bgr.cols, top_h);
    cv::Mat top = bgr(top_rect);
    cv::Mat tint(top.size(), top.type(), tint_color);
    cv::addWeighted(top, 0.30, tint, 0.70, 0.0, top);

    std::string grade_str = "POOR";
    if (q.grade == FrameQualityGrade::EXCELLENT) grade_str = "EXCELLENT";
    if (q.grade == FrameQualityGrade::MEDIUM) grade_str = "MEDIUM";
    std::string tag = q.can_save ? "[READY - Press S]"
                                 : "[SKIP - " + (q.reason.empty() ? "POOR" : q.reason) + "]";
    const std::string line1 = ascii_safe(grade_str + " " + tag);
    cv::putText(bgr, line1, cv::Point(12, 26), cv::FONT_HERSHEY_SIMPLEX, 0.72,
                cv::Scalar(255, 255, 255), 2, cv::LINE_AA);

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1) << "sharp=" << q.sharpness
        << std::setprecision(3) << " area=" << q.area_ratio
        << " margin=" << q.min_margin_ratio << " skew=" << q.skew
        << " novel=" << q.novelty_dist << " cell=" << q.grid_cell;
    cv::putText(bgr, ascii_safe(oss.str()), cv::Point(12, 54), cv::FONT_HERSHEY_SIMPLEX,
                0.48, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

    std::string line3 = status_banner.empty() ? ("reason=" + q.reason) : status_banner;
    cv::putText(bgr, ascii_safe(line3), cv::Point(12, 80), cv::FONT_HERSHEY_SIMPLEX, 0.52,
                cv::Scalar(0, 255, 255), 1, cv::LINE_AA);

    // 3x3 coverage grid top-right.
    const int cell = 22;
    const int gap = 2;
    const int grid_w = 3 * cell + 2 * gap;
    const int grid_h = grid_w;
    const int x0 = std::max(4, bgr.cols - grid_w - 10);
    const int y0 = 6;
    for (int idx = 0; idx < 9; ++idx) {
      const int row = idx / 3;
      const int col = idx % 3;
      const cv::Rect cell_rect(x0 + col * (cell + gap), y0 + row * (cell + gap), cell, cell);
      if (cell_rect.x + cell_rect.width > bgr.cols ||
          cell_rect.y + cell_rect.height > bgr.rows) {
        continue;
      }
      const int count = grid_counts[static_cast<std::size_t>(idx)];
      const cv::Scalar fill = (count > 0) ? cv::Scalar(0, 170, 0) : cv::Scalar(90, 90, 90);
      cv::rectangle(bgr, cell_rect, fill, cv::FILLED);
      cv::rectangle(bgr, cell_rect, cv::Scalar(230, 230, 230), 1);
      if (count > 0) {
        const std::string cnt = ascii_safe(std::to_string(count));
        cv::putText(bgr, cnt, cv::Point(cell_rect.x + 6, cell_rect.y + 16),
                    cv::FONT_HERSHEY_SIMPLEX, 0.38, cv::Scalar(255, 255, 255), 1,
                    cv::LINE_AA);
      }
    }
    const std::string saved_txt = ascii_safe(
        "Saved: " + std::to_string(saved_count) + " / " + std::to_string(target_count));
    const int saved_x = std::max(4, bgr.cols - 170);
    const int saved_y = std::min(top_h - 8, y0 + grid_h + 16);
    cv::putText(bgr, saved_txt, cv::Point(saved_x, std::max(12, saved_y)),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  }

  // Bottom key hint bar.
  const int bottom_h = std::min(bgr.rows, 30);
  if (bottom_h > 0) {
    const cv::Rect bot_rect(0, bgr.rows - bottom_h, bgr.cols, bottom_h);
    cv::Mat bot = bgr(bot_rect);
    cv::Mat dark(bot.size(), bot.type(), cv::Scalar(20, 20, 20));
    cv::addWeighted(bot, 0.35, dark, 0.65, 0.0, bot);
    cv::putText(bgr, "[S] Save  [F] Force Save  [C] Calibrate  [Q/ESC] Quit",
                cv::Point(10, bgr.rows - 9), cv::FONT_HERSHEY_SIMPLEX, 0.45,
                cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  }

  if (channels == 1) {
    cv::cvtColor(bgr, canvas, cv::COLOR_BGR2GRAY);
  } else if (channels == 4) {
    cv::Mat bgra;
    cv::cvtColor(bgr, bgra, cv::COLOR_BGR2BGRA);
    bgra.copyTo(canvas);
  }
}
