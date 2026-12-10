"""
GraphShield-Zero — Module M8: Explainable AI Layer
====================================================

Beginner Explanation
--------------------
When a security analyst sees an alert saying "This traffic is a DoS attack",
their first question is: "WHY do you think that?"

Module M8 answers that question by identifying:
  1. WHICH FEATURES were most important for the prediction
     (e.g., "Packet length variance" and "Flow duration" drove this decision)
  2. WHICH NODES/EDGES in the graph were suspicious
     (e.g., "Host 192.168.1.5 sending unusually high bytes/packet")
  3. WHICH TIME WINDOWS triggered the alert
     (e.g., "Windows 7 and 8 showed escalating packet rate")

Methods used:
  - SHAP (SHapley Additive exPlanations) for feature-level importance
    → Works for any ML model (baseline or deep learning)
  - Captum's IntegratedGradients for the deep model
    → Works by computing gradients from input to output
  - Transformer attention weights for temporal explanations
    → Shows which time windows the transformer focused on
"""

import sys
import logging
from pathlib import Path
from typing import Optional, List, Dict

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))

log = logging.getLogger(__name__)


# ── SHAP Explainer (for baseline models and feature-level XAI) ───────────────

class SHAPExplainer:
    """
    Feature-level explainability using SHAP values.

    What is a SHAP value?
    For each feature, SHAP tells you: "How much did THIS feature push
    the model's prediction towards or away from the predicted class?"
    Positive SHAP = feature increased confidence in prediction.
    Negative SHAP = feature decreased confidence.

    We use:
    - TreeExplainer for tree-based models (RF, XGBoost, LightGBM) — fast
    - KernelExplainer for other models — slower but model-agnostic
    """

    def __init__(self, model, model_type: str, feature_names: list,
                 background_data: np.ndarray = None):
        """
        Args:
            model:           Trained model (sklearn, xgb, lgb, or PyTorch)
            model_type:      "tree", "linear", or "deep"
            feature_names:   List of feature column names
            background_data: Small representative sample for KernelExplainer
        """
        self.model         = model
        self.model_type    = model_type
        self.feature_names = feature_names
        self.explainer     = None

        try:
            import shap
            if model_type == "tree":
                self.explainer = shap.TreeExplainer(model)
                log.info("[SHAP] TreeExplainer initialized")
            elif model_type == "linear":
                self.explainer = shap.LinearExplainer(
                    model,
                    background_data if background_data is not None
                    else np.zeros((1, len(feature_names)))
                )
                log.info("[SHAP] LinearExplainer initialized")
            else:
                # Deep model: use a small background sample
                bg = background_data[:100] if background_data is not None \
                     else np.zeros((10, len(feature_names)))
                self.explainer = shap.KernelExplainer(
                    model.predict_proba if hasattr(model, "predict_proba")
                    else model, bg
                )
                log.info("[SHAP] KernelExplainer initialized (slower)")
        except ImportError:
            log.warning("SHAP not installed. Feature explanations unavailable.")
        except Exception as e:
            log.warning(f"SHAP init failed: {e}")

    def explain(
        self,
        X: np.ndarray,
        max_samples: int = 10,
        class_idx: int = None,
    ) -> dict:
        """
        Compute SHAP values for input samples.

        Args:
            X:            [N, num_features] input array
            max_samples:  Limit samples for speed
            class_idx:    Which class to explain (None = top prediction)

        Returns:
            dict with:
              shap_values:      [N, num_features] array
              feature_names:    list of feature names
              top_features:     list of (feature_name, mean_abs_shap) sorted
        """
        if self.explainer is None:
            return {"error": "SHAP explainer not available"}

        X_sample = X[:max_samples]

        try:
            import shap
            sv = self.explainer.shap_values(X_sample)

            # For multi-class: sv is list of arrays; take the predicted class
            if isinstance(sv, list):
                sv = sv[class_idx] if class_idx is not None else sv[0]

            # Mean absolute SHAP per feature
            mean_abs = np.abs(sv).mean(axis=0)
            top_idx  = np.argsort(mean_abs)[::-1][:20]

            top_features = [
                {"feature": self.feature_names[i],
                 "importance": float(mean_abs[i])}
                for i in top_idx
            ]

            return {
                "shap_values":   sv.tolist(),
                "feature_names": self.feature_names,
                "top_features":  top_features,
                "num_samples":   len(X_sample),
            }
        except Exception as e:
            log.error(f"SHAP explain failed: {e}")
            return {"error": str(e)}


# ── Gradient-Based Explainer (for deep models using Captum) ──────────────────

class GradientExplainer:
    """
    Feature attribution using Integrated Gradients (Captum library).

    How it works:
    1. Start from a baseline input (zeros or random noise).
    2. Gradually interpolate from baseline to actual input.
    3. Compute the gradient of the model's output at each step.
    4. Integrate (sum up) all these gradients → attribution per feature.

    Features with high positive integrated gradient pushed the model
    toward predicting the given class.
    """

    def __init__(self, model: nn.Module, feature_names: list):
        self.model         = model
        self.feature_names = feature_names
        self.ig            = None

        try:
            from captum.attr import IntegratedGradients
            # Wrap model to output a single class score
            self.ig = IntegratedGradients(model)
            log.info("[Captum] IntegratedGradients explainer initialized")
        except ImportError:
            log.warning("Captum not installed. Gradient explanations unavailable.")
        except Exception as e:
            log.warning(f"Captum init failed: {e}")

    def explain(
        self,
        X: torch.Tensor,
        target_class: int,
        n_steps: int = 50,
    ) -> dict:
        """
        Compute integrated gradients for a batch of inputs.

        Args:
            X:            [N, num_features] input tensor
            target_class: Which output class to explain
            n_steps:      Interpolation steps (more = more accurate)

        Returns:
            dict with attributions and top features
        """
        if self.ig is None:
            return {"error": "Captum not available"}

        try:
            baseline = torch.zeros_like(X)
            attrs    = self.ig.attribute(
                X,
                baselines        = baseline,
                target           = target_class,
                n_steps          = n_steps,
                return_convergence_delta = False,
            )
            attrs_np  = attrs.detach().cpu().numpy()
            mean_attr = np.abs(attrs_np).mean(axis=0)
            top_idx   = np.argsort(mean_attr)[::-1][:20]

            return {
                "attributions":  attrs_np.tolist(),
                "feature_names": self.feature_names,
                "top_features":  [
                    {"feature":    self.feature_names[i],
                     "importance": float(mean_attr[i])}
                    for i in top_idx
                ],
            }
        except Exception as e:
            log.error(f"Gradient explain failed: {e}")
            return {"error": str(e)}


# ── Transformer Attention Explainer ──────────────────────────────────────────

class AttentionExplainer:
    """
    Temporal explanation from Transformer attention weights.

    The Transformer computes attention scores between ALL pairs of time windows.
    High attention from window i to window j means: "Window i found window j
    important for understanding the traffic pattern."

    We aggregate these scores to find which time windows were most influential.
    """

    @staticmethod
    def extract_attention_weights(
        model,
        sequences: torch.Tensor,
    ) -> dict:
        """
        Extract attention weights from the Temporal Transformer.

        Args:
            model:     SSTGModel with self.temporal (TemporalTransformer)
            sequences: [1, seq_len, d_model] input sequence

        Returns:
            dict with per-layer attention maps and top time windows
        """
        attn_weights = {}
        hooks        = []

        def make_hook(layer_idx):
            def hook(module, input, output):
                # TransformerEncoderLayer returns (output,) or (output, attn)
                # We need_weights=True in forward for attn
                pass
            return hook

        # Simpler approach: use output attention by patching the layer
        try:
            model.temporal.transformer.eval()
            with torch.no_grad():
                # Run through transformer, extract attention from last layer
                x = model.temporal.pos_enc(sequences)
                attn_all = []
                for layer in model.temporal.transformer.layers:
                    # Access the self-attention sub-layer
                    sa = layer.self_attn
                    _, attn = sa(x, x, x, need_weights=True, average_attn_weights=True)
                    attn_all.append(attn.squeeze(0).cpu().numpy())
                    # Pass through the full layer for next iteration
                    x = layer(x)

            # Aggregate: mean attention received per time step
            final_attn = np.mean(attn_all, axis=0)         # [seq, seq]
            received   = final_attn.sum(axis=0)             # [seq]
            top_windows= np.argsort(received)[::-1][:5]

            return {
                "attention_matrix": final_attn.tolist(),
                "per_window_score": received.tolist(),
                "top_windows":      top_windows.tolist(),
                "interpretation":   {
                    f"Window {w}": f"Attention score: {received[w]:.4f}"
                    for w in top_windows
                },
            }
        except Exception as e:
            log.warning(f"Attention extraction failed: {e}")
            return {"error": str(e)}


# ── Graph-Level Explanation ───────────────────────────────────────────────────

class GraphExplainer:
    """
    Node and edge importance explanation for the EC-GAT graph encoder.

    Uses gradient-based saliency: which nodes/edges caused the prediction?

    For each node, computes: |gradient of output w.r.t. node feature|
    High gradient → this node was important for the prediction.
    """

    @staticmethod
    def node_importance(
        model,
        batch,
        target_class: int,
        feature_names: list,
    ) -> dict:
        """
        Compute per-node importance scores using gradient saliency.

        Args:
            model:        SSTGModel
            batch:        PyG Batch with one graph
            target_class: Which class output to explain
            feature_names: List of feature names

        Returns:
            dict with node scores and top features
        """
        try:
            model.eval()
            x = batch.x.clone().requires_grad_(True)

            # Forward pass with gradient tracking
            graph_emb, node_emb = model.encoder(
                x, batch.edge_index, batch.edge_attr, batch.batch
            )

            # Compute gradient of target class score w.r.t. node features
            # Use graph embedding norm as proxy
            loss = graph_emb.norm()
            loss.backward()

            if x.grad is not None:
                node_grads    = x.grad.abs()          # [num_nodes, num_features]
                node_scores   = node_grads.sum(dim=1) # [num_nodes] overall importance
                feat_scores   = node_grads.mean(dim=0)# [num_features] per feature

                top_nodes  = node_scores.argsort(descending=True)[:5].tolist()
                top_feats  = feat_scores.argsort(descending=True)[:10].tolist()

                return {
                    "node_scores":    node_scores.tolist(),
                    "top_nodes":      top_nodes,
                    "feature_scores": feat_scores.tolist(),
                    "top_features":   [
                        {"feature":    feature_names[i] if i < len(feature_names) else f"feat_{i}",
                         "importance": float(feat_scores[i])}
                        for i in top_feats
                    ],
                }
            return {"error": "Gradient not computed"}
        except Exception as e:
            log.warning(f"Graph explanation failed: {e}")
            return {"error": str(e)}


# ── Unified XAI Interface ─────────────────────────────────────────────────────

class XAIExplainer:
    """
    Unified explainability interface for the full GraphShield-Zero system.

    Provides one-stop explanation for any prediction:
      - Feature importance (SHAP or gradient)
      - Graph node/edge importance
      - Temporal attention (which time windows triggered the alert)
      - Human-readable summary
    """

    def __init__(
        self,
        model,
        feature_names: list,
        class_names:   list,
        background_X:  np.ndarray = None,
    ):
        self.model         = model
        self.feature_names = feature_names
        self.class_names   = class_names
        self.grad_explainer = GradientExplainer(model, feature_names) \
            if isinstance(model, nn.Module) else None
        log.info("[XAI] Unified explainer initialized")

    def explain_prediction(
        self,
        X: torch.Tensor,
        predicted_class: int,
        is_unknown: bool = False,
        sequences: torch.Tensor = None,
        batch = None,
    ) -> dict:
        """
        Generate a full explanation for a single prediction.

        Returns a structured dict ready to send to the frontend.
        """
        class_name = (
            "UNKNOWN (Potential Zero-Day)"
            if is_unknown or predicted_class < 0
            else self.class_names[predicted_class]
        )

        explanation = {
            "predicted_class": class_name,
            "is_unknown":      is_unknown,
            "feature_explanation":  {},
            "temporal_explanation": {},
            "graph_explanation":    {},
            "summary":              [],
        }

        # Feature-level explanation (gradient-based)
        if self.grad_explainer and self.grad_explainer.ig is not None:
            feat_exp = self.grad_explainer.explain(
                X, target_class=max(0, predicted_class)
            )
            explanation["feature_explanation"] = feat_exp
            if "top_features" in feat_exp:
                top = feat_exp["top_features"][:3]
                explanation["summary"].append(
                    f"Most influential features: "
                    + ", ".join(f['feature'] for f in top)
                )

        # Temporal explanation
        if sequences is not None and self.model is not None:
            attn_exp = AttentionExplainer.extract_attention_weights(
                self.model, sequences
            )
            explanation["temporal_explanation"] = attn_exp
            if "top_windows" in attn_exp:
                explanation["summary"].append(
                    f"Most suspicious time windows: "
                    + str(attn_exp["top_windows"])
                )

        # Unknown alert message
        if is_unknown:
            explanation["summary"].append(
                "⚠️ Traffic pattern does not match any known attack class. "
                "Potential zero-day or novel attack. Manual investigation recommended."
            )

        return explanation
