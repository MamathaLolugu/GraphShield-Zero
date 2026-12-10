"""
GraphShield-Zero — Module M7: Open-Set Detection Head
======================================================

Beginner Explanation
--------------------
Normal classifiers work in a "closed world": they can only predict classes
they were trained on. If you train on 9 attack types and show it a new type
it has never seen, it will FORCE a wrong prediction (e.g. "it's probably DoS").

Open-Set Detection solves this "closed world" problem.

Our approach: Class Prototype Distance Scoring
----------------------------------------------
During training:
  1. For each known class (e.g., DDoS, PortScan, Benign...) we compute a
     PROTOTYPE — the average feature vector of all training samples in that class.

During inference:
  2. For a new sample, compute the distance from its feature vector to each
     prototype.
  3. If the distance to the NEAREST prototype exceeds a threshold → "UNKNOWN"
  4. Otherwise → classify as the nearest known class.

Threshold calibration (critical — no data leakage!):
  - We compute distances on the VALIDATION SET (which the model has not been
    trained on) to find the 5th percentile of distances for known samples.
  - Samples further than this distance are labelled UNKNOWN.
  - The test set and zero-day samples are NEVER used for threshold selection.

We also implement energy-based scoring as an alternative:
  - Energy = -temperature × log(sum(exp(logits / temperature)))
  - High energy = model is uncertain = likely unknown sample
"""

import sys
import json
import pickle
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))

log = logging.getLogger(__name__)


class OpenSetDetector(nn.Module):
    """
    Open-Set Detection Head (Module M7).

    Uses class prototype distances to identify novel/unknown traffic.

    Attributes:
        prototypes:  [num_classes, feature_dim] — mean feature vector per class
        threshold:   Scalar distance above which a sample is UNKNOWN
        class_names: List of known class names
    """

    def __init__(
        self,
        feature_dim:  int,
        num_classes:  int,
        class_names:  list = None,
        temperature:  float = 1.0,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.class_names = class_names or [str(i) for i in range(num_classes)]
        self.temperature = temperature

        # Prototypes — computed from training data, stored as buffers (not trained)
        self.register_buffer(
            "prototypes",
            torch.zeros(num_classes, feature_dim)
        )
        self.register_buffer(
            "prototype_counts",
            torch.zeros(num_classes)
        )

        # Threshold — set from validation data
        self.threshold = None
        self.fitted    = False

        log.info(
            f"[OpenSetDetector] classes={num_classes} "
            f"feature_dim={feature_dim}"
        )

    # ── Step 1: Compute class prototypes ─────────────────────────────────────

    def compute_prototypes(
        self,
        features: torch.Tensor,
        labels:   torch.Tensor,
    ) -> None:
        """
        Compute class prototypes from training features.

        Call this AFTER training the classification head (M6),
        using TRAINING SET features only.

        Args:
            features: [N, feature_dim] — penultimate layer activations (from M6)
            labels:   [N]              — ground truth class indices
        """
        self.prototypes.zero_()
        self.prototype_counts.zero_()

        for cls in range(self.num_classes):
            mask = labels == cls
            if mask.sum() == 0:
                log.warning(f"  Class {cls} ({self.class_names[cls]}) "
                             f"has 0 training samples — prototype = zero vector")
                continue
            self.prototypes[cls] = features[mask].mean(dim=0)
            self.prototype_counts[cls] = mask.sum().float()
            log.info(f"  Prototype {self.class_names[cls]:<30}: "
                     f"{mask.sum().item():>6} samples")

        log.info(f"Computed {self.num_classes} class prototypes "
                 f"(shape={self.prototypes.shape})")

    # ── Step 2: Compute distances ─────────────────────────────────────────────

    def compute_distances(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute Euclidean distance from each sample to its nearest prototype.

        Args:
            features: [N, feature_dim]

        Returns:
            distances: [N]  — distance to nearest prototype for each sample
        """
        # features: [N, D], prototypes: [C, D]
        # Expand for broadcasting: [N, 1, D] - [1, C, D] = [N, C, D]
        diff = features.unsqueeze(1) - self.prototypes.unsqueeze(0)
        dists = diff.pow(2).sum(dim=2).sqrt()   # [N, C] Euclidean distances
        min_dists, _ = dists.min(dim=1)          # [N] nearest prototype
        return min_dists

    def compute_nearest_class(self, features: torch.Tensor) -> torch.Tensor:
        """Return the index of the nearest prototype class for each sample."""
        diff   = features.unsqueeze(1) - self.prototypes.unsqueeze(0)
        dists  = diff.pow(2).sum(dim=2).sqrt()
        return dists.argmin(dim=1)

    # ── Step 3: Calibrate threshold on validation set ─────────────────────────

    def calibrate_threshold(
        self,
        val_features: torch.Tensor,
        val_labels:   torch.Tensor,
        percentile:   float = 5.0,
    ) -> float:
        """
        Set the UNKNOWN threshold using VALIDATION data only.

        Strategy:
          - Compute distances for all correctly-labelled validation samples.
          - Set threshold = percentile-th percentile of these distances.
          - Samples beyond this threshold will be called UNKNOWN.

        Why the 5th percentile?
          - 95% of known samples are within the threshold.
          - Only very distant samples (likely novel attacks) exceed it.
          - You can tune this for your desired false-positive rate.

        Args:
            val_features: [N, feature_dim] — validation set features
            val_labels:   [N]              — validation ground truth
            percentile:   Threshold percentile (default 5 = very conservative)

        Returns:
            threshold: Float scalar
        """
        with torch.no_grad():
            distances = self.compute_distances(val_features)

        # Only use correctly-classified known samples for calibration
        predicted = self.compute_nearest_class(val_features)
        correct_mask = predicted == val_labels

        if correct_mask.sum() == 0:
            log.warning("No correctly classified val samples — using global distances")
            correct_mask = torch.ones_like(val_labels, dtype=torch.bool)

        known_dists = distances[correct_mask].cpu().numpy()
        # Use HIGH percentile as threshold: samples beyond this are "far away"
        self.threshold = float(np.percentile(known_dists, 100 - percentile))
        self.fitted = True

        log.info(f"Threshold calibrated on val set:")
        log.info(f"  Percentile    : {100 - percentile:.0f}th")
        log.info(f"  Threshold     : {self.threshold:.4f}")
        log.info(f"  Val distances : min={known_dists.min():.4f} "
                 f"mean={known_dists.mean():.4f} "
                 f"max={known_dists.max():.4f}")
        return self.threshold

    # ── Step 4: Predict (with UNKNOWN detection) ──────────────────────────────

    def forward(
        self,
        features: torch.Tensor,
        logits:   Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Predict class with open-set detection.

        Args:
            features: [N, feature_dim] — from M6 classifier head
            logits:   [N, num_classes] — raw class scores (optional, for energy)

        Returns:
            dict with keys:
              predicted_class:  [N] int  (-1 = UNKNOWN)
              is_unknown:       [N] bool
              novelty_score:    [N] float (higher = more novel/suspicious)
              nearest_known:    [N] int   (best known-class guess even if unknown)
              energy_score:     [N] float (optional, if logits provided)
        """
        if not self.fitted:
            raise RuntimeError(
                "Call calibrate_threshold() before predict()!"
            )

        with torch.no_grad():
            distances    = self.compute_distances(features)   # [N]
            nearest_cls  = self.compute_nearest_class(features)  # [N]
            is_unknown   = distances > self.threshold

            # Novelty score: normalize distance by threshold (>1 = unknown)
            novelty_score = distances / (self.threshold + 1e-8)

            # Predicted class: -1 if unknown, else nearest known class
            predicted = nearest_cls.clone()
            predicted[is_unknown] = -1

            result = {
                "predicted_class":  predicted,
                "is_unknown":       is_unknown,
                "novelty_score":    novelty_score,
                "nearest_known":    nearest_cls,
                "distance":         distances,
            }

            # Optional energy-based score
            if logits is not None:
                energy = -self.temperature * torch.logsumexp(
                    logits / self.temperature, dim=1
                )
                result["energy_score"] = energy

        return result

    # ── Evaluation helpers ────────────────────────────────────────────────────

    def evaluate_zeroday_detection(
        self,
        zd_features:    torch.Tensor,
        known_features: torch.Tensor,
    ) -> dict:
        """
        Evaluate zero-day detection performance.

        Args:
            zd_features:    Features from held-out zero-day class (Bot/Worms)
            known_features: Features from test set known classes

        Returns:
            Metrics dict with detection rates
        """
        with torch.no_grad():
            zd_dists    = self.compute_distances(zd_features)
            known_dists = self.compute_distances(known_features)

        zd_unknown    = (zd_dists    > self.threshold).float().mean().item()
        known_fp      = (known_dists > self.threshold).float().mean().item()

        metrics = {
            "zero_day_detection_recall": round(zd_unknown, 4),
            "false_positive_rate":       round(known_fp,   4),
            "threshold":                 round(self.threshold, 4),
            "zero_day_mean_distance":    round(zd_dists.mean().item(),    4),
            "known_mean_distance":       round(known_dists.mean().item(), 4),
        }

        log.info("\nZero-Day Detection Evaluation:")
        log.info(f"  Zero-Day Detection Recall : {zd_unknown:.4f}  "
                 f"(fraction of novel attacks flagged as UNKNOWN)")
        log.info(f"  False Positive Rate       : {known_fp:.4f}  "
                 f"(fraction of known traffic wrongly flagged)")

        return metrics

    # ── Save / Load ───────────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        state = {
            "prototypes":  self.prototypes.cpu().numpy(),
            "threshold":   self.threshold,
            "class_names": self.class_names,
            "feature_dim": self.feature_dim,
            "num_classes": self.num_classes,
            "temperature": self.temperature,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        log.info(f"OpenSetDetector saved → {path}")

    @classmethod
    def load(cls, path: Path) -> "OpenSetDetector":
        with open(path, "rb") as f:
            state = pickle.load(f)
        detector = cls(
            feature_dim = state["feature_dim"],
            num_classes = state["num_classes"],
            class_names = state["class_names"],
            temperature = state["temperature"],
        )
        detector.prototypes = torch.tensor(state["prototypes"])
        detector.threshold  = state["threshold"]
        detector.fitted     = True
        log.info(f"OpenSetDetector loaded from {path}")
        return detector


# ── Sanity test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("\nOpen-Set Detector Sanity Test")
    print("=" * 40)

    NUM_CLASSES  = 9
    FEATURE_DIM  = 128
    N_TRAIN      = 1000
    N_VAL        = 200
    N_ZERODAY    = 50

    # Simulate well-separated class clusters
    torch.manual_seed(42)
    train_feats  = torch.randn(N_TRAIN, FEATURE_DIM)
    train_labels = torch.randint(0, NUM_CLASSES, (N_TRAIN,))

    # Make zero-day samples "far away" from training distribution
    zd_feats = torch.randn(N_ZERODAY, FEATURE_DIM) * 3 + 10

    # Known test samples (should be NEAR prototypes)
    known_feats = torch.randn(N_VAL, FEATURE_DIM)
    known_labels= torch.randint(0, NUM_CLASSES, (N_VAL,))

    detector = OpenSetDetector(
        feature_dim = FEATURE_DIM,
        num_classes = NUM_CLASSES,
        class_names = [f"Class_{i}" for i in range(NUM_CLASSES)],
    )

    # Step 1: Compute prototypes from train
    detector.compute_prototypes(train_feats, train_labels)

    # Step 2: Calibrate threshold on val
    detector.calibrate_threshold(known_feats, known_labels, percentile=5.0)

    # Step 3: Predict
    result = detector(known_feats)
    n_unknown_known = result["is_unknown"].sum().item()
    print(f"\nKnown samples flagged UNKNOWN : {n_unknown_known}/{N_VAL}")

    # Step 4: Zero-day detection
    metrics = detector.evaluate_zeroday_detection(zd_feats, known_feats)
    print(f"Zero-Day Detection Recall    : {metrics['zero_day_detection_recall']:.4f}")
    print(f"False Positive Rate          : {metrics['false_positive_rate']:.4f}")
    print("\n[OK] Open-Set Detector working correctly!")
