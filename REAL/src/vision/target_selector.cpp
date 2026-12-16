#include "vision/target_selector.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

namespace real_vision {
namespace {

bool finite_armor(const Armor& a) {
  if (!a.pnp_valid) {
    return false;
  }
  if (!std::isfinite(a.cos_inc) || !std::isfinite(a.center_dist_sq_px)) {
    return false;
  }
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(a.p_body_m[i]) || !std::isfinite(a.n_body[i]) || !std::isfinite(a.t_body[i])) {
      return false;
    }
  }
  for (float v : a.corners_norm) {
    if (!std::isfinite(v)) {
      return false;
    }
  }
  return true;
}

// Explicit deterministic class priority for priority_mode == "class_priority":
// Hero(ONE) first, then infantry 2/3/4/5, then sentry, then any other armor.
int class_priority_rank(ArmorName name) {
  switch (name) {
    case ArmorName::ONE:
      return 0;
    case ArmorName::THREE:
    case ArmorName::FOUR:
    case ArmorName::FIVE:
    case ArmorName::TWO:
      return 1;
    case ArmorName::SENTRY:
      return 2;
    case ArmorName::OUTPOST:
    case ArmorName::BASE:
      return 3;
    case ArmorName::NOT_ARMOR:
    default:
      return 4;
  }
}

}  // namespace

TargetSelector::TargetSelector(const VisionConfig& config) : config_(config) {
  const std::string color = config_.target_selection.enemy_color;
  if (color == "red") {
    enemy_color_ = Color::RED;
  } else if (color == "blue") {
    enemy_color_ = Color::BLUE;
  } else {
    // "auto_from_referee": default to RED until set_enemy_color() is called
    enemy_color_ = Color::RED;
  }
}

void TargetSelector::reset() {
  has_lock_ = false;
  locked_id_ = ArmorName::NOT_ARMOR;
  last_seen_ts_ns_ = 0;
  target_epoch_ = 0;
}

Color TargetSelector::resolve_enemy_color() const {
  return enemy_color_;
}

void TargetSelector::set_enemy_color(Color enemy_color) {
  enemy_color_ = enemy_color;
}

void TargetSelector::fill_class_info(ArmorName name, TargetSelectionResult& result) const {
  TargetClassInfo info = config_.class_info_for(name);
  result.armor_size = info.armor_size;
  result.cls_onehot = info.cls_onehot;
}

ArmorName TargetSelector::pick_new_target(
    const std::map<ArmorName, std::vector<std::size_t>>& groups,
    const std::vector<Armor>& armors) const {
  const std::string mode = config_.target_selection.priority_mode;
  ArmorName best_name = ArmorName::NOT_ARMOR;
  double best_score = std::numeric_limits<double>::infinity();
  int best_prio = std::numeric_limits<int>::max();
  int best_num = std::numeric_limits<int>::max();
  bool found = false;

  for (const auto& kv : groups) {
    const ArmorName name = kv.first;
    if (kv.second.empty()) {
      continue;
    }
    double score = std::numeric_limits<double>::infinity();
    if (mode == "nearest_dist") {
      for (const std::size_t idx : kv.second) {
        const double d = static_cast<double>(armors[idx].p_body_m.norm());
        if (d < score) {
          score = d;
        }
      }
    } else {
      // "nearest_center" (default) and tie-break for "class_priority"
      for (const std::size_t idx : kv.second) {
        const double s = static_cast<double>(armors[idx].center_dist_sq_px);
        if (s < score) {
          score = s;
        }
      }
    }
    const int prio = (mode == "class_priority") ? class_priority_rank(name) : 0;
    const int num = static_cast<int>(name);
    bool better = false;
    if (prio != best_prio) {
      better = prio < best_prio;
    } else if (score != best_score) {
      better = score < best_score;
    } else {
      better = num < best_num;
    }
    if (!found || better) {
      best_name = name;
      best_score = score;
      best_prio = prio;
      best_num = num;
      found = true;
    }
  }
  return best_name;
}

TargetSelectionResult TargetSelector::select(const std::vector<Armor>& armors, int64_t exposure_ts_ns) {
  TargetSelectionResult result;
  result.locked_id = locked_id_;
  result.target_epoch = target_epoch_;

  std::map<ArmorName, std::vector<std::size_t>> groups;
  const Color target_color = resolve_enemy_color();
  for (std::size_t i = 0; i < armors.size(); ++i) {
    const Armor& a = armors[i];
    if (!finite_armor(a)) {
      continue;
    }
    if (use_color_filter_ && a.color != target_color) {
      continue;
    }
    groups[a.name].push_back(i);
  }

  const int64_t hold_ns = static_cast<int64_t>(std::llround(config_.target_selection.lock_hold_ms * 1e6));
  const bool locked_visible = has_lock_ && groups.find(locked_id_) != groups.end();

  bool choose_new = false;
  ArmorName chosen = ArmorName::NOT_ARMOR;
  if (locked_visible) {
    chosen = locked_id_;
    last_seen_ts_ns_ = std::max(last_seen_ts_ns_, exposure_ts_ns);
  } else if (has_lock_ && (exposure_ts_ns - last_seen_ts_ns_) <= hold_ns) {
    // Locked target temporarily missing: hold lock, output no valid plate so the
    // RL policy coasts on its internal GRU/Kalman prediction.
    result.has_valid_target = false;
    result.locked_id = locked_id_;
    result.target_epoch = target_epoch_;
    fill_class_info(locked_id_, result);
    return result;
  } else {
    if (groups.empty()) {
      if (has_lock_ && (exposure_ts_ns - last_seen_ts_ns_) > hold_ns) {
        has_lock_ = false;
        locked_id_ = ArmorName::NOT_ARMOR;
      }
      result.has_valid_target = false;
      result.locked_id = locked_id_;
      result.target_epoch = target_epoch_;
      fill_class_info(locked_id_, result);
      return result;
    }
    choose_new = true;
    chosen = pick_new_target(groups, armors);
    if (groups.find(chosen) == groups.end()) {
      result.has_valid_target = false;
      result.locked_id = locked_id_;
      result.target_epoch = target_epoch_;
      fill_class_info(locked_id_, result);
      return result;
    }
    const bool is_switch = (!has_lock_) || (chosen != locked_id_);
    locked_id_ = chosen;
    has_lock_ = true;
    last_seen_ts_ns_ = exposure_ts_ns;
    if (is_switch) {
      ++target_epoch_;
    }
  }
  (void)choose_new;

  auto& idxs = groups[chosen];
  std::sort(idxs.begin(), idxs.end(), [&armors](std::size_t lhs, std::size_t rhs) {
    const double sl = -static_cast<double>(armors[lhs].cos_inc) +
                      1e-8 * static_cast<double>(armors[lhs].center_dist_sq_px);
    const double sr = -static_cast<double>(armors[rhs].cos_inc) +
                      1e-8 * static_cast<double>(armors[rhs].center_dist_sq_px);
    if (sl != sr) {
      return sl < sr;
    }
    return lhs < rhs;
  });

  const std::size_t max_plates = static_cast<std::size_t>(config_.target_selection.max_plates_per_target);
  const std::size_t take = std::min(max_plates, idxs.size());
  result.selected_indices.assign(idxs.begin(), idxs.begin() + static_cast<std::ptrdiff_t>(take));

  result.locked_id = chosen;
  result.target_epoch = target_epoch_;
  result.has_valid_target = !result.selected_indices.empty();
  fill_class_info(chosen, result);
  return result;
}

}  // namespace real_vision
