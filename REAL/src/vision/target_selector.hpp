#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

#include "common/calib_config.hpp"
#include "vision/vision_types.hpp"

namespace real_vision {

using real_aim::TargetClassInfo;
using real_aim::VisionConfig;

struct TargetSelectionResult {
  bool has_valid_target = false;
  ArmorName locked_id = ArmorName::NOT_ARMOR;
  uint64_t target_epoch = 0;
  std::vector<std::size_t> selected_indices;  // indices into input armors
  float armor_size = 0.0f;
  std::array<float, 3> cls_onehot{{1.0f, 0.0f, 0.0f}};
};

// Enemy-color filter + multi-target ID locking (with hold debounce) +
// same-ID Top-3 cos_inc descending sorting (ADR-012).
class TargetSelector {
 public:
  explicit TargetSelector(const VisionConfig& config);

  void reset();
  void set_enemy_color(Color enemy_color);

  TargetSelectionResult select(const std::vector<Armor>& armors, int64_t exposure_ts_ns);

  ArmorName locked_id() const { return locked_id_; }
  uint64_t target_epoch() const { return target_epoch_; }

 private:
  Color resolve_enemy_color() const;
  ArmorName pick_new_target(const std::map<ArmorName, std::vector<std::size_t>>& groups,
                            const std::vector<Armor>& armors) const;
  void fill_class_info(ArmorName name, TargetSelectionResult& result) const;
  void clear_switch_candidate();

  VisionConfig config_;
  bool use_color_filter_ = true;
  Color enemy_color_ = Color::RED;
  bool has_lock_ = false;
  ArmorName locked_id_ = ArmorName::NOT_ARMOR;
  int64_t last_seen_ts_ns_ = 0;
  uint64_t target_epoch_ = 0;
  ArmorName switch_candidate_ = ArmorName::NOT_ARMOR;
  int switch_candidate_frames_ = 0;
};

}  // namespace real_vision
