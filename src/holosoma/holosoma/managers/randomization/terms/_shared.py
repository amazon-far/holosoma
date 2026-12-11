"""Constants shared by the randomization term modules (locomotion + objects)."""

from __future__ import annotations

# PhysX caps the number of unique materials per scene, so IsaacSim material DR fills a fixed bucket
# table and assigns each shape a bucket. 64 buckets keep the quantile staircase close to continuous.
_MATERIAL_NUM_BUCKETS = 64
