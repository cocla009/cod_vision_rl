"""
5-Stage Adaptive 4x4 Curriculum Scheduler with Dual Promotion Metrics (HitRate AND Hits/sec)
and 25% Replay Mix of Earlier Stages to Prevent Catastrophic Forgetting.
"""
from __future__ import annotations
from collections import deque
import torch


class AdaptiveCurriculum:
    def __init__(self, curr_cfg: dict, device: torch.device) -> None:
        self.cfg = curr_cfg
        self.enabled = bool(curr_cfg.get("enabled", True))
        self.stages = curr_cfg["stages"]
        self.replay_ratio = float(curr_cfg.get("replay_previous_ratio", 0.25))
        self.window = int(curr_cfg.get("promote_window_episodes", 200))
        self.device = device

        self.stage_idx = 0 if self.enabled else (len(self.stages) - 1)
        self.ep_hits = deque(maxlen=self.window)
        self.ep_shots = deque(maxlen=self.window)
        self.ep_durations = deque(maxlen=self.window)

    @property
    def current_stage(self) -> dict:
        return self.stages[self.stage_idx]

    @property
    def dr_scale(self) -> float:
        return float(self.current_stage["dr_scale"])

    def record_episodes(
        self,
        hits: torch.Tensor,
        shots: torch.Tensor,
        durations_s: torch.Tensor,
    ) -> bool:
        """Record completed episode stats and check dual promotion criteria (HitRate AND Hits/s)."""
        for h, s, d in zip(hits.tolist(), shots.tolist(), durations_s.tolist()):
            self.ep_hits.append(float(h))
            self.ep_shots.append(float(s))
            self.ep_durations.append(max(float(d), 1e-3))

        if not self.enabled or self.stage_idx >= len(self.stages) - 1:
            return False
        if len(self.ep_hits) < self.window:
            return False

        tot_hits = sum(self.ep_hits)
        tot_shots = sum(self.ep_shots)
        tot_time = sum(self.ep_durations)
        hit_rate = tot_hits / max(tot_shots, 1.0)
        hps = tot_hits / max(tot_time, 1e-3)

        st = self.current_stage
        if hit_rate >= float(st["promote_hit_rate"]) and hps >= float(st["promote_hits_per_sec"]):
            self.stage_idx += 1
            self.ep_hits.clear()
            self.ep_shots.clear()
            self.ep_durations.clear()
            return True
        return False

    def get_metrics(self) -> dict[str, float]:
        tot_hits = sum(self.ep_hits) if self.ep_hits else 0.0
        tot_shots = sum(self.ep_shots) if self.ep_shots else 0.0
        tot_time = sum(self.ep_durations) if self.ep_durations else 1.0
        return {
            "stage_idx": float(self.stage_idx),
            "hit_rate": tot_hits / max(tot_shots, 1.0),
            "hits_per_sec": tot_hits / max(tot_time, 1e-3),
            "shots_per_sec": tot_shots / max(tot_time, 1e-3),
        }

    def sample_reset_params(self, n: int) -> dict:
        """Sample ego_modes, tgt_modes, and speed limits with 25% previous-stage replay mix."""
        dev = self.device
        cur = self.current_stage

        ego_choices = torch.tensor(cur["ego_modes"], dtype=torch.long, device=dev)
        tgt_choices = torch.tensor(cur["target_modes"], dtype=torch.long, device=dev)
        if self.stage_idx == len(self.stages) - 1:
            ego_w = self.cfg.get("stage5_ego_weights")
            tgt_w = self.cfg.get("stage5_tgt_weights")
        else:
            ego_w = tgt_w = None
        if ego_w is not None and len(ego_w) == len(ego_choices):
            ego_idx = torch.multinomial(
                torch.tensor(ego_w, dtype=torch.float32, device=dev), n, replacement=True
            )
            ego_modes = ego_choices[ego_idx]
        else:
            ego_modes = ego_choices[torch.randint(0, len(ego_choices), (n,), device=dev)]
        if tgt_w is not None and len(tgt_w) == len(tgt_choices):
            tgt_idx = torch.multinomial(
                torch.tensor(tgt_w, dtype=torch.float32, device=dev), n, replacement=True
            )
            tgt_modes = tgt_choices[tgt_idx]
        else:
            tgt_modes = tgt_choices[torch.randint(0, len(tgt_choices), (n,), device=dev)]

        # Optional Stage5 hard-cell weighting: one categorical over the 4x4 ego x target grid.
        cell_w = self.cfg.get("stage5_cell_weights") if self.stage_idx == len(self.stages) - 1 else None
        if cell_w is not None and len(cell_w) == 16:
            cell_idx = torch.multinomial(
                torch.tensor(cell_w, dtype=torch.float32, device=dev), n, replacement=True
            )
            ego_modes = ego_choices[cell_idx // 4]
            tgt_modes = tgt_choices[cell_idx % 4]

        # 25% replay of earlier stages (including Stage 1 static precision!) to prevent forgetting
        if self.stage_idx > 0 and self.replay_ratio > 0.0:
            replay_mask = torch.rand(n, device=dev) < self.replay_ratio
            if replay_mask.any():
                # Sample from Stage 0 (static) or random earlier stage
                prev_idx = int(torch.randint(0, self.stage_idx, (1,)).item())
                prev = self.stages[prev_idx]
                pe = torch.tensor(prev["ego_modes"], dtype=torch.long, device=dev)
                pt = torch.tensor(prev["target_modes"], dtype=torch.long, device=dev)
                ego_modes = torch.where(replay_mask, pe[torch.randint(0, len(pe), (n,), device=dev)], ego_modes)
                tgt_modes = torch.where(replay_mask, pt[torch.randint(0, len(pt), (n,), device=dev)], tgt_modes)

        return {
            "ego_modes": ego_modes,
            "tgt_modes": tgt_modes,
            "dist_range": (float(cur["dist_range"][0]), float(cur["dist_range"][1])),
            "dist_far_frac": float(cur.get("dist_far_frac", 0.0)),
            "dist_far_range": tuple(cur.get("dist_far_range", (5.5, 8.0))),
            "ego_v_max": float(cur["ego_vel_max"]),
            "ego_w_max": float(cur["ego_spin_max"]),
            "tgt_v_max": float(cur["target_vel_max"]),
            "tgt_w_max": float(cur["target_spin_max"]),
            "dr_scale": float(cur["dr_scale"]),
        }
