"""
src/explain.py
==============
Full XAI (Explainability) pipeline for ETGT-FRD.

Components
----------
1. AttentionVisualizer  — per-layer attention maps from the model's stored weights.
2. CaptumExplainer     — Integrated Gradients / GuidedBackprop via Captum.
3. GNNExplainerWrapper — Wrapper around PyG's GNNExplainer for subgraph masks.
4. PGExplainerWrapper  — Wrapper around PyG's PGExplainer for inductive masks.
5. FraudRingExplainer  — NOVEL: Louvain community detection on attention-weighted
                         subgraphs + natural language explanation generation.

Novel Fraud Ring Explainer — Method
------------------------------------
Given a target fraudulent node t:
  a. Extract the k-hop ego-subgraph.
  b. Weight edges by attention scores from the final TGT layer.
  c. Run Louvain community detection on this attributed subgraph.
  d. Identify the community containing t.
  e. Compute community statistics: size, fraud fraction, time-step span.
  f. Generate a human-readable natural language explanation using a Jinja2 template,
     e.g. "This transaction belongs to a 7-node fraud ring connected within 2 time
     steps. 71% of the ring members are flagged as illicit, showing a coordinated
     mixing pattern consistent with peel-chain obfuscation."
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from jinja2 import Template
from torch import Tensor

logger = logging.getLogger(__name__)

# Conditional imports so the file loads even without optional packages
try:
    import community as community_louvain   # python-louvain
    LOUVAIN_AVAILABLE = True
except ImportError:
    LOUVAIN_AVAILABLE = False
    logger.warning("python-louvain not installed. FraudRingExplainer will be limited.")

try:
    import networkx as nx
    NX_AVAILABLE = True
except ImportError:
    NX_AVAILABLE = False

try:
    from captum.attr import IntegratedGradients, Saliency
    CAPTUM_AVAILABLE = True
except ImportError:
    CAPTUM_AVAILABLE = False
    logger.warning("Captum not installed. CaptumExplainer will be disabled.")

try:
    from torch_geometric.explain import Explainer, GNNExplainer, PGExplainer
    from torch_geometric.explain.config import (
        ExplainerConfig,
        ModelConfig,
        ThresholdConfig,
    )
    PYG_EXPLAIN_AVAILABLE = True
except ImportError:
    PYG_EXPLAIN_AVAILABLE = False
    logger.warning("PyG Explainer modules not available.")

from torch_geometric.utils import k_hop_subgraph


# ---------------------------------------------------------------------------
# 1. Attention Visualizer
# ---------------------------------------------------------------------------

class AttentionVisualizer:
    """
    Visualise inherent attention weights stored by the ETGT-FRD model.

    These require NO extra computation — they are a by-product of inference.
    """

    def __init__(self, model: Any) -> None:
        self.model = model

    def get_maps(self) -> List[Dict]:
        """
        Return attention maps from all TGT layers after a forward pass.

        Returns
        -------
        list of {'layer': int, 'weights': Tensor (E, H)}
        """
        return self.model.get_attention_maps()

    def top_k_edges(
        self,
        edge_index: Tensor,
        layer_idx: int = -1,
        k: int = 10,
    ) -> Dict:
        """
        Return the top-k edges by mean attention weight in the specified layer.

        Parameters
        ----------
        edge_index : (2, E)
        layer_idx  : which TGT layer (-1 = last)
        k          : number of top edges

        Returns
        -------
        dict with 'src_nodes', 'dst_nodes', 'scores'
        """
        maps = self.get_maps()
        if not maps:
            return {}

        layer_data = maps[layer_idx]
        w = layer_data["weights"]          # (E, H)
        mean_attn = w.mean(dim=1)          # (E,)

        topk = torch.topk(mean_attn, min(k, mean_attn.shape[0]))
        idx  = topk.indices

        return {
            "layer":     layer_data["layer"],
            "src_nodes": edge_index[0, idx].cpu().tolist(),
            "dst_nodes": edge_index[1, idx].cpu().tolist(),
            "scores":    topk.values.cpu().tolist(),
        }

    def node_attention_importance(
        self, edge_index: Tensor, num_nodes: int, layer_idx: int = -1
    ) -> Tensor:
        """
        Aggregate attention INTO each node (in-attention) as an importance score.

        Returns shape (N,) float tensor.
        """
        maps = self.get_maps()
        if not maps:
            return torch.zeros(num_nodes)

        w = maps[layer_idx]["weights"].mean(dim=1)   # (E,)
        importance = torch.zeros(num_nodes)
        dst = edge_index[1]
        importance.scatter_add_(0, dst.cpu(), w.cpu())
        return importance


# ---------------------------------------------------------------------------
# 2. Captum Explainer
# ---------------------------------------------------------------------------

class CaptumExplainer:
    """
    Node and edge attribution using Captum's Integrated Gradients.

    Wraps the model in a functional form accepted by Captum's API.
    """

    def __init__(self, model: Any, device: torch.device) -> None:
        self.model  = model
        self.device = device
        if not CAPTUM_AVAILABLE:
            logger.warning("Captum not available — CaptumExplainer disabled.")

    def _model_fn(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        """Wrapper returning illicit-class logits for Captum."""
        logits, _ = self.model(x, edge_index, edge_attr)
        return logits[:, 1]    # fraud class

    def node_attribution(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        target_node: int,
        n_steps: int = 20,
        num_hops: int = 2,
    ) -> Tensor:
        """
        Compute Integrated Gradients attribution for target_node features.

        Operates on the k-hop ego-subgraph only (not the full 200K graph)
        to avoid out-of-memory errors.

        Returns
        -------
        attributions : (feat_dim,) — feature importance for target node
        """
        if not CAPTUM_AVAILABLE:
            return torch.zeros(x.shape[1])

        self.model.eval()

        # Extract ego-subgraph for memory efficiency
        subset, sub_ei, mapping, edge_mask = k_hop_subgraph(
            target_node, num_hops=num_hops,
            edge_index=edge_index, relabel_nodes=True,
            num_nodes=x.shape[0],
        )
        target_in_sub = mapping.item() if mapping.numel() == 1 else int(mapping[0])

        x_sub    = x[subset].to(self.device).detach()
        ea_sub   = edge_attr[edge_mask].to(self.device)
        ei_sub   = sub_ei.to(self.device)

        x_sub_req = x_sub.clone().requires_grad_(True)

        def _model_sub(inp: Tensor) -> Tensor:
            logits, _ = self.model(inp, ei_sub, ea_sub)
            return logits[target_in_sub : target_in_sub + 1, 1]

        ig = IntegratedGradients(_model_sub)
        baseline = torch.zeros_like(x_sub_req)

        try:
            attr, _ = ig.attribute(
                x_sub_req, baseline,
                n_steps=n_steps,
                return_convergence_delta=True,
            )
            # Return attributions for the target node only
            return attr[target_in_sub].detach().cpu()
        except Exception as e:
            logger.warning("Captum IG node attribution failed: %s", e)
            return torch.zeros(x.shape[1])

    def edge_attribution(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        target_node: int,
        n_steps: int = 20,
        num_hops: int = 2,
    ) -> Tensor:
        """
        Compute IG attribution over edge features in the ego-subgraph.

        Returns
        -------
        attributions : (sub_E, edge_feat_dim)
        """
        if not CAPTUM_AVAILABLE:
            return torch.zeros(edge_attr.shape[1])

        self.model.eval()

        subset, sub_ei, mapping, edge_mask = k_hop_subgraph(
            target_node, num_hops=num_hops,
            edge_index=edge_index, relabel_nodes=True,
            num_nodes=x.shape[0],
        )
        target_in_sub = mapping.item() if mapping.numel() == 1 else int(mapping[0])

        x_sub  = x[subset].to(self.device)
        ei_sub = sub_ei.to(self.device)
        ea_sub = edge_attr[edge_mask].to(self.device).detach()
        ea_req = ea_sub.clone().requires_grad_(True)

        if ea_sub.shape[0] == 0:
            # No edges in the subgraph — nothing to attribute
            return torch.zeros(edge_attr.shape[1])

        def _model_ea(ea: Tensor) -> Tensor:
            logits, _ = self.model(x_sub, ei_sub, ea)
            # Return scalar fraud logit for target node so IG gradients are well-defined
            return logits[target_in_sub, 1].unsqueeze(0)

        ig = IntegratedGradients(_model_ea)
        try:
            attr, _ = ig.attribute(
                ea_req, torch.zeros_like(ea_req),
                n_steps=n_steps, return_convergence_delta=True,
            )
            return attr.detach().cpu()
        except Exception as e:
            logger.warning("Captum IG edge attribution failed: %s", e)
            return torch.zeros(edge_attr.shape[1])


# ---------------------------------------------------------------------------
# 3. GNNExplainer Wrapper
# ---------------------------------------------------------------------------

class GNNExplainerWrapper:
    """
    Wraps PyG's GNNExplainer around ETGT-FRD for subgraph / feature masks.
    """

    def __init__(self, model: Any, cfg: dict, device: torch.device) -> None:
        self.model  = model
        self.cfg    = cfg
        self.device = device

        if not PYG_EXPLAIN_AVAILABLE:
            logger.warning("PyG Explainer not available.")
            self.explainer = None
            return

        # PyG Explainer requires a model that returns a raw Tensor (logits),
        # NOT a tuple. Wrap ETGT-FRD so it returns only logits.
        import torch.nn as _nn
        class _LogitsOnlyWrapper(_nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner
            def forward(self, x, edge_index, **kwargs):
                edge_attr = kwargs.get("edge_attr", None)
                if edge_attr is None:
                    edge_attr = torch.zeros(edge_index.shape[1], 2, device=x.device)
                logits, _ = self.inner(x, edge_index, edge_attr)
                return logits

        self._logits_wrapper = _LogitsOnlyWrapper(model)

        ec = cfg["explainability"]["gnexplainer"]
        self.explainer = Explainer(
            model=self._logits_wrapper,
            algorithm=GNNExplainer(epochs=ec["epochs"], lr=ec["lr"]),
            explanation_type="model",
            node_mask_type="attributes",
            edge_mask_type="object",
            model_config=ModelConfig(
                mode="multiclass_classification",
                task_level="node",
                return_type="raw",
            ),
        )
        self.num_hops = ec["num_hops"]
        self.top_k = ec["top_k_edges"]

    def explain_node(
        self,
        node_idx: int,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
    ) -> Optional[Any]:
        """Explain a single node prediction."""
        if self.explainer is None:
            return None
        self.model.eval()
        try:
            explanation = self.explainer(
                x.to(self.device),
                edge_index.to(self.device),
                target=None,
                index=node_idx,
                edge_attr=edge_attr.to(self.device),
            )
            return explanation
        except Exception as e:
            logger.error("GNNExplainer failed: %s", e)
            return None


# ---------------------------------------------------------------------------
# 4. PGExplainer Wrapper
# ---------------------------------------------------------------------------

class PGExplainerWrapper:
    """
    Wraps PyG's PGExplainer (inductive, trained once for all nodes).
    """

    def __init__(self, model: Any, cfg: dict, device: torch.device) -> None:
        self.model  = model
        self.cfg    = cfg
        self.device = device
        self.fitted = False

        if not PYG_EXPLAIN_AVAILABLE:
            logger.warning("PyG PGExplainer not available.")
            self.explainer = None
            return

        ec = cfg["explainability"]["pgexplainer"]
        self.explainer = Explainer(
            model=model,
            algorithm=PGExplainer(epochs=ec["epochs"], lr=ec["lr"]),
            explanation_type="phenomenon",
            edge_mask_type="object",
            model_config=ModelConfig(
                mode="multiclass_classification",
                task_level="node",
                return_type="raw",
            ),
        )

    def fit(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        target: Tensor,
        train_mask: Tensor,
    ) -> None:
        """Train PGExplainer on training nodes."""
        if self.explainer is None:
            return
        self.model.eval()
        train_idx = torch.where(train_mask)[0]
        ec = self.cfg["explainability"]["pgexplainer"]

        try:
            for epoch in range(ec["epochs"]):
                for node_idx in train_idx[:500]:   # limit for speed
                    self.explainer.algorithm.train(
                        epoch,
                        self.model,
                        x.to(self.device),
                        edge_index.to(self.device),
                        target=target.to(self.device),
                        index=node_idx.item(),
                        edge_attr=edge_attr.to(self.device),
                    )
            self.fitted = True
            logger.info("PGExplainer fitted on %d training nodes.", len(train_idx[:500]))
        except Exception as e:
            logger.error("PGExplainer fitting failed: %s", e)

    def explain_node(
        self,
        node_idx: int,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        target: Tensor,
    ) -> Optional[Any]:
        if self.explainer is None or not self.fitted:
            return None
        try:
            return self.explainer(
                x.to(self.device),
                edge_index.to(self.device),
                target=target.to(self.device),
                index=node_idx,
                edge_attr=edge_attr.to(self.device),
            )
        except Exception as e:
            logger.error("PGExplainer explain failed: %s", e)
            return None


# ---------------------------------------------------------------------------
# 5. Fraud Ring Explainer  <- NOVEL CONTRIBUTION
# ---------------------------------------------------------------------------

# Jinja2 template for natural language explanations
_NL_TEMPLATE = Template("""\
🔴 **FRAUD RING DETECTED**

Transaction **{{ tx_id }}** belongs to a **{{ ring_size }}-node fraud cluster**
detected within time-steps {{ ts_start }}-{{ ts_end }}.

📊 **Ring Statistics:**
- **Fraud fraction:** {{ fraud_pct }}% of ring members flagged as illicit
- **Time span:** {{ time_span }} time-step(s) (temporal locality: {{ locality }})
- **Community cohesion:** {{ cohesion_score|round(3) }} (Louvain modularity contribution)
- **Avg. fraud probability:** {{ avg_fraud_prob|round(3) }}

🔍 **Structural Pattern:** {{ pattern }}

📝 **Interpretation:** {{ interpretation }}

⚠️ **Confidence:** {{ confidence }}
""")

_PATTERN_LOOKUP = {
    "peel_chain":  "Peel-chain obfuscation - funds split across multiple short-lived nodes",
    "mixing":      "Mixing service signature - high in-degree hub with many small outputs",
    "layering":    "Layering pattern - sequential cross-step transactions to obscure origin",
    "clustering":  "Tight clustering - highly interconnected nodes exchanging value rapidly",
    "generic":     "Anomalous subgraph structure inconsistent with licit transaction patterns",
}


class FraudRingExplainer:
    """
    Novel Explainer: Community-Based Fraud Ring Detection + NL Generation.

    Algorithm
    ---------
    1. Extract the attention-weighted k-hop ego-subgraph around the target.
    2. Build a NetworkX weighted graph (edge weight = mean attention).
    3. Run Louvain community detection on the weighted graph.
    4. Find the community containing the target node.
    5. Compute statistics: ring size, fraud fraction, temporal span, cohesion.
    6. Infer structural pattern from ring properties.
    7. Generate natural language explanation via Jinja2 template.

    Parameters
    ----------
    cfg : dict from config.yaml
    """

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        fr = cfg["explainability"]["fraud_ring"]
        self.resolution          = fr["resolution"]
        self.min_ring_size       = fr["min_ring_size"]
        self.max_ring_size       = fr["max_ring_size"]
        self.time_window         = fr["time_window"]
        self.suspicion_threshold = fr["suspicion_threshold"]

        if not (LOUVAIN_AVAILABLE and NX_AVAILABLE):
            logger.warning(
                "python-louvain / networkx missing. FraudRingExplainer will "
                "return basic explanations only."
            )

    def explain(
        self,
        node_idx: int,
        data: Any,                   # PyG Data object
        fraud_probs: Tensor,         # (N,) illicit probabilities
        attention_weights: Tensor,   # (E,) mean attention per edge
        tx_ids: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Generate a full fraud ring explanation for the given node.

        Returns
        -------
        dict with keys:
          'nl_explanation', 'ring_nodes', 'ring_stats', 'pattern'
        """
        if not (LOUVAIN_AVAILABLE and NX_AVAILABLE):
            return self._fallback_explanation(node_idx, fraud_probs, tx_ids)

        # ---- Step 1: k-hop subgraph ----------------------------------------
        subset, sub_edge_idx, mapping, edge_mask = k_hop_subgraph(
            node_idx,
            num_hops=self.cfg["explainability"]["gnexplainer"]["num_hops"],
            edge_index=data.edge_index,
            relabel_nodes=True,
            num_nodes=data.num_nodes,
        )
        # map original node indices inside subset
        target_in_sub = mapping.item() if mapping.numel() == 1 else mapping[0].item()

        # ---- Step 2: Build weighted NetworkX graph -------------------------
        G = nx.DiGraph()
        sub_nodes = subset.cpu().tolist()
        G.add_nodes_from(sub_nodes)

        sub_edge_idx_cpu = sub_edge_idx.cpu()
        attn_sub = attention_weights[edge_mask].cpu()  # (sub_E,)

        for e_idx in range(sub_edge_idx_cpu.shape[1]):
            s = subset[sub_edge_idx_cpu[0, e_idx]].item()
            d = subset[sub_edge_idx_cpu[1, e_idx]].item()
            w = attn_sub[e_idx].item()
            G.add_edge(s, d, weight=w)

        # Louvain works on undirected
        G_undir = G.to_undirected()

        # ---- Step 3: Louvain community detection ---------------------------
        partition = community_louvain.best_partition(
            G_undir, resolution=self.resolution, weight="weight"
        )
        target_community_id = partition.get(node_idx, -1)
        ring_nodes = [
            n for n, c in partition.items() if c == target_community_id
        ]

        # ---- Step 4: Compute ring statistics --------------------------------
        ring_nodes = ring_nodes[: self.max_ring_size]   # cap
        ring_probs = fraud_probs[ring_nodes].cpu().numpy()
        ring_ts    = data.time_step[ring_nodes].cpu().numpy()
        ring_labels = data.y[ring_nodes].cpu().numpy()

        known_flags = ring_labels[ring_labels >= 0]
        illicit_count = (known_flags == 1).sum()
        total_known   = len(known_flags) if len(known_flags) > 0 else 1
        fraud_pct     = round(100.0 * illicit_count / total_known)

        ts_start  = int(ring_ts.min())
        ts_end    = int(ring_ts.max())
        time_span = ts_end - ts_start + 1
        locality  = "tight" if time_span <= self.time_window else "spread"

        # Cohesion: mean intra-ring edge weight
        intra_weights = [
            d["weight"]
            for u, v, d in G.edges(data=True)
            if u in ring_nodes and v in ring_nodes
        ]
        cohesion = float(np.mean(intra_weights)) if intra_weights else 0.0

        avg_fraud_prob = float(ring_probs.mean())

        # ---- Step 5: Infer structural pattern --------------------------------
        ring_size = len(ring_nodes)
        pattern_key = self._infer_pattern(G, ring_nodes, time_span)

        # ---- Step 6: Confidence ----------------------------------------
        above_threshold = fraud_pct >= self.suspicion_threshold * 100
        confidence = "HIGH" if above_threshold and ring_size >= self.min_ring_size else "MEDIUM"

        # ---- Step 7: NL interpretation -------------------------------------
        interpretation = self._build_interpretation(
            fraud_pct, time_span, ring_size, pattern_key, avg_fraud_prob
        )

        tx_id_str = (
            str(tx_ids[node_idx]) if tx_ids is not None else str(node_idx)
        )

        nl_explanation = _NL_TEMPLATE.render(
            tx_id=tx_id_str,
            ring_size=ring_size,
            ts_start=ts_start,
            ts_end=ts_end,
            fraud_pct=fraud_pct,
            time_span=time_span,
            locality=locality,
            cohesion_score=cohesion,
            avg_fraud_prob=avg_fraud_prob,
            pattern=_PATTERN_LOOKUP.get(pattern_key, _PATTERN_LOOKUP["generic"]),
            interpretation=interpretation,
            confidence=confidence,
        )

        return {
            "nl_explanation": nl_explanation,
            "ring_nodes":     ring_nodes,
            "ring_stats": {
                "ring_size":      ring_size,
                "fraud_pct":      fraud_pct,
                "ts_start":       ts_start,
                "ts_end":         ts_end,
                "time_span":      time_span,
                "cohesion":       cohesion,
                "avg_fraud_prob": avg_fraud_prob,
                "confidence":     confidence,
            },
            "pattern": pattern_key,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _infer_pattern(
        self, G: Any, ring_nodes: List[int], time_span: int
    ) -> str:
        """Heuristically infer the structural pattern of the fraud ring."""
        ring_sub = G.subgraph(ring_nodes)
        in_degrees  = dict(ring_sub.in_degree())
        out_degrees = dict(ring_sub.out_degree())

        max_in  = max(in_degrees.values(), default=0)
        max_out = max(out_degrees.values(), default=0)
        n = len(ring_nodes)

        if time_span == 1:
            return "clustering"
        elif max_in > n * 0.5:
            return "mixing"
        elif max_out > n * 0.5:
            return "peel_chain"
        elif time_span > 3:
            return "layering"
        return "generic"

    def _build_interpretation(
        self,
        fraud_pct: float,
        time_span: int,
        ring_size: int,
        pattern: str,
        avg_prob: float,
    ) -> str:
        """Build a plain-English interpretation sentence."""
        if fraud_pct >= 70:
            severity = "strongly suggest coordinated illicit activity"
        elif fraud_pct >= 40:
            severity = "indicate suspicious coordinated behaviour"
        else:
            severity = "show anomalous patterns worth investigation"

        span_str = (
            "within a single time-step" if time_span == 1
            else f"across {time_span} time-steps"
        )

        return (
            f"The {ring_size}-node cluster {span_str} and {severity}. "
            f"The average model-assigned fraud probability is {avg_prob:.2%}, "
            f"consistent with a {pattern.replace('_', ' ')} structure."
        )

    def _fallback_explanation(
        self,
        node_idx: int,
        fraud_probs: Tensor,
        tx_ids: Optional[np.ndarray],
    ) -> Dict:
        """Return a simplified explanation when community detection is unavailable."""
        prob = fraud_probs[node_idx].item()
        tx_id_str = str(tx_ids[node_idx]) if tx_ids is not None else str(node_idx)
        return {
            "nl_explanation": (
                f"Transaction {tx_id_str} has a fraud probability of {prob:.2%}. "
                "Community detection libraries not available for ring analysis."
            ),
            "ring_nodes": [node_idx],
            "ring_stats": {"avg_fraud_prob": prob},
            "pattern": "unknown",
        }


# ---------------------------------------------------------------------------
# Top-level XAI Pipeline
# ---------------------------------------------------------------------------

class XAIPipeline:
    """
    Unified XAI pipeline that orchestrates all explainability methods.

    Usage
    -----
    >>> pipeline = XAIPipeline(model, cfg, device)
    >>> result = pipeline.explain(node_idx, data, splits)
    """

    def __init__(self, model: Any, cfg: dict, device: torch.device) -> None:
        self.model  = model
        self.cfg    = cfg
        self.device = device

        self.attention_viz  = AttentionVisualizer(model)
        self.captum         = CaptumExplainer(model, device)
        self.gnn_explainer  = GNNExplainerWrapper(model, cfg, device)
        self.pg_explainer   = PGExplainerWrapper(model, cfg, device)
        self.ring_explainer = FraudRingExplainer(cfg)

    def fit_pg_explainer(
        self,
        data: Any,
        splits: Dict,
        probs: Tensor,
    ) -> None:
        """Train PGExplainer once on training data."""
        self.pg_explainer.fit(
            data.x, data.edge_index, data.edge_attr,
            probs.argmax(dim=1), splits["train"],
        )

    def explain(
        self,
        node_idx: int,
        data: Any,
        fraud_probs: Tensor,
        save_dir: Optional[Path] = None,
        fast_mode: bool = True,
    ) -> Dict:
        """
        Generate a comprehensive explanation for a single transaction.

        Parameters
        ----------
        fast_mode : bool
            If True, skip GNNExplainer (200-epoch optimization) for fast CLI use.
            Set False only when doing batch analysis and you have GPU time.

        Returns
        -------
        dict with all explanation artefacts.
        """
        self.model.eval()
        result: Dict[str, Any] = {"node_idx": node_idx}

        # 1. Run forward pass to populate attention maps
        with torch.no_grad():
            logits, full_probs = self.model(
                data.x.to(self.device),
                data.edge_index.to(self.device),
                data.edge_attr.to(self.device),
            )
        fraud_probs = full_probs[:, 1].cpu()

        # 2. Attention maps
        attn_maps = self.attention_viz.get_maps()
        result["attention_maps"] = attn_maps
        result["top_k_edges"] = self.attention_viz.top_k_edges(
            data.edge_index,
            layer_idx=-1,
            k=self.cfg["explainability"]["gnexplainer"]["top_k_edges"],
        )
        # Mean attention per edge (last layer)
        if attn_maps:
            mean_attn = attn_maps[-1]["weights"].mean(dim=1).cpu()
        else:
            mean_attn = torch.ones(data.edge_index.shape[1])

        # 3. Captum node attributions (ego-subgraph only — fast)
        result["node_attributions"] = self.captum.node_attribution(
            data.x, data.edge_index, data.edge_attr, node_idx
        )
        result["edge_attributions"] = self.captum.edge_attribution(
            data.x, data.edge_index, data.edge_attr, node_idx
        )

        # 4. GNNExplainer (slow: 200-epoch optimization — skip in fast_mode)
        if fast_mode:
            result["gnn_explanation"] = None
            logger.info("GNNExplainer skipped (fast_mode=True). Use fast_mode=False for full XAI.")
        else:
            result["gnn_explanation"] = self.gnn_explainer.explain_node(
                node_idx, data.x, data.edge_index, data.edge_attr
            )

        # 5. Fraud Ring Explainer
        ring_result = self.ring_explainer.explain(
            node_idx=node_idx,
            data=data,
            fraud_probs=fraud_probs,
            attention_weights=mean_attn,
            tx_ids=getattr(data, "tx_ids", None),
        )
        result.update(ring_result)

        # 6. Prediction summary
        node_fraud_prob = fraud_probs[node_idx].item()
        result["fraud_prob"]      = node_fraud_prob
        result["predicted_class"] = 1 if node_fraud_prob >= 0.5 else 0

        logger.info(
            "Explained node %d | fraud_prob=%.4f | pattern=%s",
            node_idx, result["fraud_prob"], result.get("pattern", "N/A"),
        )

        # 7. Save explanation text
        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            txt_path = save_dir / f"node_{node_idx}_explanation.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(result.get("nl_explanation", "No explanation generated."))
            logger.info("Saved explanation to %s", txt_path)

        return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import yaml
    from src.data_loader import EllipticDataLoader, load_config
    from src.model import ETGT_FRD
    from src.utils import get_device, load_checkpoint, setup_logging

    parser = argparse.ArgumentParser(description="ETGT-FRD XAI Pipeline")
    parser.add_argument("--tx_id",    type=str, default=None, help="Transaction ID")
    parser.add_argument("--node_idx", type=int, default=0,    help="Node index fallback")
    parser.add_argument("--config",   type=str, default="config.yaml")
    args = parser.parse_args()

    setup_logging()
    cfg    = load_config(args.config)
    device = get_device(cfg)

    # Load data — keep on CPU so tx_ids (numpy array) stays accessible
    loader = EllipticDataLoader(cfg)
    data, splits = loader.load()
    # Do NOT move data to device here; XAIPipeline moves tensors internally

    # Load model
    model = ETGT_FRD.from_config(cfg).to(device)
    ckpt_path = Path(cfg["paths"]["checkpoints"]) / "best_model.pt"
    if ckpt_path.exists():
        load_checkpoint(model, ckpt_path, device=str(device))
    else:
        print("No checkpoint found. Using random weights (demo mode).")

    # Resolve node index from tx_id
    node_idx = args.node_idx
    if args.tx_id is not None and hasattr(data, "tx_ids"):
        tx_map = {str(tx): i for i, tx in enumerate(data.tx_ids)}
        if args.tx_id in tx_map:
            node_idx = tx_map[args.tx_id]
            logger.info("Resolved tx_id '%s' -> node_idx %d", args.tx_id, node_idx)
        else:
            print(f"tx_id '{args.tx_id}' not found in dataset. Using node_idx={node_idx}.")

    # Run XAI pipeline
    try:
        pipeline = XAIPipeline(model, cfg, device)
        with torch.no_grad():
            _, probs = model(
                data.x.to(device),
                data.edge_index.to(device),
                data.edge_attr.to(device),
            )
        probs = probs.cpu()

        result = pipeline.explain(
            node_idx, data, probs[:, 1],
            save_dir=Path(cfg["paths"]["explanations"]),
        )

        # Print emoji-safe output for Windows console
        explanation = result.get("nl_explanation", "No explanation generated.")
        safe_text = explanation.encode("ascii", errors="replace").decode("ascii")

        print("\n" + "=" * 60)
        print(safe_text)
        print("=" * 60)
        print(f"\nFraud probability : {result.get('fraud_prob', 0):.4f}")
        print(f"Predicted class   : {'ILLICIT' if result.get('predicted_class') == 1 else 'LICIT'}")
        print(f"Fraud ring pattern: {result.get('pattern', 'N/A')}")
        ring_stats = result.get("ring_stats", {})
        if ring_stats:
            print(f"Ring size         : {ring_stats.get('ring_size', 'N/A')}")
            print(f"Fraud fraction    : {ring_stats.get('fraud_pct', 0):.0f}%")
            print(f"Confidence        : {ring_stats.get('confidence', 'N/A')}")
        print("=" * 60)

    except Exception as e:
        logger.error("XAI pipeline failed: %s", e, exc_info=True)
        raise

