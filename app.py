"""
app.py
======
Streamlit Dashboard for ETGT-FRD: Explainable Fraud Detection.

Features
--------
- Transaction ID lookup + fraud probability
- Interactive 2-hop ego-graph visualization (streamlit-agraph)
- Attention heatmap per transformer layer
- Fraud Ring natural language explanation
- Top-K suspicious edges highlighted
- Model comparisons table
- Temporal distribution charts
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import yaml

# Ensure project root on path
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Page Config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ETGT-FRD | Fraud Detection Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    /* Base */
    .main { background-color: #0E1117; }
    h1, h2, h3 { color: #E8ECEF; }

    /* Metric tiles */
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #1E2330 0%, #2A3040 100%);
        border: 1px solid #3A4050;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.4);
    }

    /* Fraud alert box */
    .fraud-alert {
        background: linear-gradient(135deg, #3d0000 0%, #5c0000 100%);
        border-left: 4px solid #E84855;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 12px 0;
        color: #FFD0D0;
        font-size: 0.95rem;
        white-space: pre-wrap;
    }

    /* Safe box */
    .safe-box {
        background: linear-gradient(135deg, #003d1e 0%, #005c2e 100%);
        border-left: 4px solid #2DCC70;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 12px 0;
        color: #C0FFD8;
        font-size: 0.95rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] { background: #161B26; }
    .stButton > button {
        background: linear-gradient(135deg, #E84855, #C0392B);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1.5rem;
        transition: transform 0.2s;
    }
    .stButton > button:hover { transform: scale(1.03); }

    /* Separator */
    hr { border-color: #2A3040; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers: load config & data (cached)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading config…")
def get_config():
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


@st.cache_resource(show_spinner="Loading graph data…")
def get_data_and_model(cfg):
    from src.data_loader import EllipticDataLoader
    from src.model import ETGT_FRD

    device = torch.device("cpu")

    loader = EllipticDataLoader(cfg)
    data, splits = loader.load()

    model = ETGT_FRD.from_config(cfg)
    ckpt_path = Path(cfg["paths"]["checkpoints"]) / "best_model.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        st.sidebar.success("✅ Model checkpoint loaded")
    else:
        st.sidebar.warning("⚠️ No checkpoint found — using random weights (demo mode)")

    model.eval()
    return data, splits, model, device


@st.cache_data(show_spinner="Running inference…")
def run_inference(_model, _data, _device):
    """Run full-graph inference (cached)."""
    with torch.no_grad():
        logits, probs = _model(
            _data.x.to(_device),
            _data.edge_index.to(_device),
            _data.edge_attr.to(_device),
        )
    return probs.cpu()


def get_tx_map(data):
    """Build txId → node_idx lookup."""
    if hasattr(data, "tx_ids"):
        return {str(tx): i for i, tx in enumerate(data.tx_ids)}
    return {str(i): i for i in range(data.num_nodes)}


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar(cfg):
    st.sidebar.image(
        "https://img.icons8.com/external-flat-juicy-fish/96/external-blockchain-blockchain-flat-juicy-fish-4.png",
        width=60,
    )
    st.sidebar.title("🔍 ETGT-FRD")
    st.sidebar.caption("Explainable Temporal Graph Transformer\nfor Fraud Ring Detection")
    st.sidebar.markdown("---")

    tx_input = st.sidebar.text_input(
        "🔎 Transaction ID",
        placeholder="e.g. 230425980",
        help="Enter an Elliptic Bitcoin transaction ID",
    )
    graph_depth = st.sidebar.slider("Ego-graph depth", 1, 3, cfg["dashboard"]["graph_depth"])
    top_k = st.sidebar.slider("Top-K attention edges", 3, 20, cfg["dashboard"]["top_k_attention"])
    show_attn_map = st.sidebar.checkbox("Show attention heatmap", value=True)
    show_captum   = st.sidebar.checkbox("Show Captum attributions", value=False)
    run_ring      = st.sidebar.checkbox("Run Fraud Ring Explainer", value=True)

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**ETGT-FRD** combines:\n"
        "- 🌊 Wavelet temporal encoding\n"
        "- 🔀 Multi-head temporal graph transformer\n"
        "- 🔍 Fraud ring community detection\n"
        "- 📝 Natural language explanations"
    )

    return tx_input, graph_depth, top_k, show_attn_map, show_captum, run_ring


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------

def render_header():
    st.markdown(
        """
        <div style="background:linear-gradient(135deg,#1A1A2E,#16213E,#0F3460);
                    border-radius:16px;padding:32px 40px;margin-bottom:24px;
                    border:1px solid #3A4060;">
            <h1 style="color:#E8ECEF;margin:0;font-size:2.2rem;">
                🔍 ETGT-FRD Fraud Detection Dashboard
            </h1>
            <p style="color:#8A9BB5;margin:8px 0 0;font-size:1rem;">
                Explainable Temporal Graph Transformer · Elliptic Bitcoin Dataset ·
                Real-time transaction analysis with fraud ring detection
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Overview metrics
# ---------------------------------------------------------------------------

def render_overview_metrics(data, probs, splits):
    illicit_count = int((data.y == 1).sum())
    licit_count   = int((data.y == 0).sum())
    unknown_count = int((data.y == -1).sum())
    total_flagged = int((probs[:, 1] > 0.5).sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", f"{data.num_nodes:,}")
    c2.metric("Illicit (labelled)", f"{illicit_count:,}", f"{100*illicit_count/(illicit_count+licit_count):.1f}%")
    c3.metric("Licit (labelled)", f"{licit_count:,}")
    c4.metric("Model Flagged (>0.5)", f"{total_flagged:,}")


# ---------------------------------------------------------------------------
# Transaction prediction panel
# ---------------------------------------------------------------------------

def render_prediction(node_idx, data, probs, cfg):
    fraud_prob = probs[node_idx, 1].item()
    licit_prob = probs[node_idx, 0].item()
    true_label = data.y[node_idx].item()
    ts         = data.time_step[node_idx].item()
    tx_id_str  = str(data.tx_ids[node_idx]) if hasattr(data, "tx_ids") else str(node_idx)

    st.markdown("#### 🧾 Transaction Analysis")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transaction ID", tx_id_str)
    c2.metric("Time-Step", str(ts))
    c3.metric("Fraud Probability", f"{fraud_prob:.3f}", delta=None)
    label_str = {1: "🔴 Illicit", 0: "🟢 Licit", -1: "❓ Unknown"}
    c4.metric("Ground Truth", label_str.get(true_label, "Unknown"))

    # Gauge chart
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=fraud_prob * 100,
            number={"suffix": "%", "font": {"size": 36, "color": "#E8ECEF"}},
            delta={"reference": 50, "valueformat": ".1f"},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#8A9BB5"},
                "bar": {"color": "#E84855" if fraud_prob > 0.5 else "#2DCC70"},
                "steps": [
                    {"range": [0, 30],  "color": "#1A3020"},
                    {"range": [30, 70], "color": "#2A2A20"},
                    {"range": [70, 100], "color": "#3A1020"},
                ],
                "threshold": {
                    "line": {"color": "white", "width": 3},
                    "thickness": 0.8,
                    "value": 50,
                },
                "bgcolor": "#1E2330",
                "bordercolor": "#3A4050",
            },
            title={"text": "Fraud Risk Score", "font": {"color": "#8A9BB5"}},
        )
    )
    fig.update_layout(
        paper_bgcolor="#1E2330",
        font_color="#E8ECEF",
        height=280,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Verdict box
    if fraud_prob > 0.5:
        st.markdown(
            f'<div class="fraud-alert">⚠️ <b>HIGH FRAUD RISK</b><br>'
            f'This transaction has a <b>{fraud_prob:.1%}</b> probability of being illicit.<br>'
            f'Recommendation: Flag for AML compliance review.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="safe-box">✅ <b>LOW FRAUD RISK</b><br>'
            f'This transaction appears licit (fraud prob: <b>{fraud_prob:.1%}</b>).</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Ego-graph visualization
# ---------------------------------------------------------------------------

def render_ego_graph(node_idx, data, probs, depth, top_k):
    """Render an interactive ego-graph with plotly."""
    try:
        import networkx as nx
        from torch_geometric.utils import k_hop_subgraph

        subset, sub_ei, mapping, edge_mask = k_hop_subgraph(
            node_idx, num_hops=depth,
            edge_index=data.edge_index,
            relabel_nodes=False,
            num_nodes=data.num_nodes,
        )
        subset_set = set(subset.tolist())

        G = nx.DiGraph()
        for n in subset.tolist():
            label = int(data.y[n].item())
            G.add_node(n, fraud_prob=float(probs[n, 1]), label=label)

        ei = data.edge_index[:, edge_mask]
        for i in range(ei.shape[1]):
            s, d = ei[0, i].item(), ei[1, i].item()
            G.add_edge(s, d)

        pos = nx.spring_layout(G, seed=42, k=1.5)

        edge_x, edge_y = [], []
        for s, d in G.edges():
            x0, y0 = pos[s]; x1, y1 = pos[d]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=0.8, color="#4A5060"),
            hoverinfo="none",
            mode="lines",
        )

        node_x = [pos[n][0] for n in G.nodes()]
        node_y = [pos[n][1] for n in G.nodes()]
        node_colors = [probs[n, 1].item() for n in G.nodes()]
        node_sizes  = [20 if n == node_idx else 12 for n in G.nodes()]
        node_text   = [
            f"Node {n}<br>Fraud prob: {probs[n, 1]:.3f}"
            for n in G.nodes()
        ]

        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode="markers",
            hoverinfo="text",
            hovertext=node_text,
            marker=dict(
                showscale=True,
                colorscale="RdYlGn_r",
                color=node_colors,
                size=node_sizes,
                cmin=0, cmax=1,
                colorbar=dict(
                    thickness=12,
                    title=dict(text="Fraud Prob", font=dict(color="#8A9BB5")),
                    tickfont=dict(color="#8A9BB5"),
                ),
                line=dict(width=2, color="#E84855" if node_idx in G.nodes() else "#3A4050"),
            ),
        )

        fig = go.Figure(data=[edge_trace, node_trace])
        fig.update_layout(
            title=f"Ego-Graph (depth={depth}) around node {node_idx}",
            title_font=dict(color="#E8ECEF"),
            showlegend=False,
            hovermode="closest",
            margin=dict(l=10, r=10, t=40, b=10),
            paper_bgcolor="#1E2330",
            plot_bgcolor="#1E2330",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=450,
        )
        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.warning(f"Ego-graph rendering failed: {e}")


# ---------------------------------------------------------------------------
# Attention heatmap
# ---------------------------------------------------------------------------

def render_attention_maps(model, data):
    attn_maps = model.get_attention_maps()
    if not attn_maps:
        st.info("No attention maps available. Run inference first.")
        return

    layer_idx = st.selectbox(
        "Select Transformer Layer",
        options=list(range(len(attn_maps))),
        format_func=lambda x: f"Layer {x}",
    )
    w = attn_maps[layer_idx]["weights"].cpu().numpy()  # (E, H)
    num_heads = w.shape[1]

    fig = px.imshow(
        w[:200].T,
        labels=dict(x="Edge Index (first 200)", y="Attention Head", color="Weight"),
        aspect="auto",
        color_continuous_scale="hot",
        title=f"Layer {layer_idx} Attention Weights",
    )
    fig.update_layout(
        paper_bgcolor="#1E2330",
        plot_bgcolor="#1E2330",
        font_color="#E8ECEF",
        height=300,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Head-level mean
    head_means = w.mean(axis=0)
    fig2 = px.bar(
        x=[f"Head {i}" for i in range(num_heads)],
        y=head_means,
        color=head_means,
        color_continuous_scale="RdYlGn",
        title="Mean Attention per Head (Last Layer)",
    )
    fig2.update_layout(
        paper_bgcolor="#1E2330", font_color="#E8ECEF", height=250,
        xaxis_title="", yaxis_title="Mean Attention",
    )
    st.plotly_chart(fig2, use_container_width=True)


# ---------------------------------------------------------------------------
# Fraud Ring Explainer panel
# ---------------------------------------------------------------------------

def render_fraud_ring(node_idx, data, probs, model, cfg):
    try:
        from src.explain import FraudRingExplainer

        # Need attention weights — run forward
        with torch.no_grad():
            _, ps = model(data.x, data.edge_attr.new_zeros(1, 1)[:0],  # pass dummy
                          data.edge_index, data.edge_attr)
        # Actually do a proper forward pass
        with torch.no_grad():
            _, ps = model(data.x, data.edge_index, data.edge_attr)

        attn_maps = model.get_attention_maps()
        if attn_maps:
            mean_attn = attn_maps[-1]["weights"].mean(dim=1).cpu()
        else:
            mean_attn = torch.ones(data.edge_index.shape[1])

        explainer = FraudRingExplainer(cfg)
        result = explainer.explain(
            node_idx=node_idx,
            data=data,
            fraud_probs=probs[:, 1].cpu(),
            attention_weights=mean_attn,
            tx_ids=getattr(data, "tx_ids", None),
        )

        st.markdown(result.get("nl_explanation", "No explanation generated."))

        stats = result.get("ring_stats", {})
        if stats:
            c1, c2, c3 = st.columns(3)
            c1.metric("Ring Size", stats.get("ring_size", "N/A"))
            c2.metric("Fraud Fraction", f"{stats.get('fraud_pct', 0):.0f}%")
            c3.metric("Time Span", f"{stats.get('time_span', 'N/A')} steps")

    except Exception as e:
        st.error(f"Fraud Ring Explainer error: {e}")
        st.exception(e)


# ---------------------------------------------------------------------------
# Temporal distribution chart
# ---------------------------------------------------------------------------

def render_temporal_chart(data, probs):
    ts = data.time_step.numpy()
    fraud_ps = probs[:, 1].numpy()

    df_ts = {}
    for t in sorted(set(ts.tolist())):
        mask = ts == t
        df_ts[t] = float(fraud_ps[mask].mean())

    fig = px.line(
        x=list(df_ts.keys()),
        y=list(df_ts.values()),
        labels={"x": "Time Step", "y": "Mean Fraud Probability"},
        title="Mean Fraud Probability per Time Step",
        markers=True,
    )
    fig.add_hline(y=0.5, line_dash="dash", line_color="#E84855", annotation_text="Threshold")
    fig.update_layout(
        paper_bgcolor="#1E2330",
        plot_bgcolor="#1E2330",
        font_color="#E8ECEF",
        height=300,
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Model Comparison Table
# ---------------------------------------------------------------------------

def render_comparison_table(cfg):
    result_path = Path(cfg["paths"]["results"]) / "baselines_results.json"
    if not result_path.exists():
        st.info("No baseline results found. Run `python -m src.baselines` first.")
        return

    with open(result_path) as f:
        results = json.load(f)

    rows = []
    for model_name, m in results.items():
        rows.append({
            "Model": model_name,
            "F1-Illicit": f"{m.get('f1_illicit', 0):.4f}",
            "AUC-ROC": f"{m.get('roc_auc', 0):.4f}",
            "Avg Precision": f"{m.get('avg_precision', 0):.4f}",
            "Recall": f"{m.get('recall_illicit', 0):.4f}",
            "Precision": f"{m.get('precision_illicit', 0):.4f}",
        })

    import pandas as pd
    df = pd.DataFrame(rows)
    st.dataframe(
        df.style.highlight_max(axis=0, subset=["F1-Illicit", "AUC-ROC"], color="#1A3A20"),
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------

def main():
    render_header()
    cfg = get_config()

    try:
        data, splits, model, device = get_data_and_model(cfg)
    except Exception as e:
        st.error(f"Failed to load data or model: {e}")
        st.exception(e)
        return

    (tx_input, graph_depth, top_k,
     show_attn_map, show_captum, run_ring) = render_sidebar(cfg)

    # Run inference
    probs = run_inference(model, data, device)

    # --- Tab layout ---
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Transaction Analysis",
        "📊 Temporal Overview",
        "📈 Model Comparison",
        "ℹ️ About",
    ])

    # ---- Tab 1: Transaction Analysis ----
    with tab1:
        tx_map = get_tx_map(data)

        if tx_input:
            if tx_input in tx_map:
                node_idx = tx_map[tx_input]
                st.markdown("---")
                render_prediction(node_idx, data, probs, cfg)
                st.markdown("---")

                col_left, col_right = st.columns([3, 2])

                with col_left:
                    st.markdown("#### 🕸️ Ego-Graph")
                    render_ego_graph(node_idx, data, probs, graph_depth, top_k)

                with col_right:
                    if show_attn_map:
                        st.markdown("#### 🌡️ Attention Maps")
                        # Trigger forward to populate attention maps
                        with torch.no_grad():
                            model(data.x, data.edge_index, data.edge_attr)
                        render_attention_maps(model, data)

                if run_ring:
                    st.markdown("---")
                    st.markdown("#### 🔴 Fraud Ring Analysis")
                    with torch.no_grad():
                        model(data.x, data.edge_index, data.edge_attr)
                    render_fraud_ring(node_idx, data, probs, model, cfg)

            else:
                st.error(f"Transaction ID `{tx_input}` not found in dataset.")
                # Show sample IDs
                sample_ids = list(tx_map.keys())[:5]
                st.info(f"Sample IDs: {', '.join(sample_ids)}")
        else:
            st.markdown("---")
            render_overview_metrics(data, probs, splits)
            st.markdown("---")
            st.markdown(
                "**👈 Enter a Transaction ID in the sidebar to analyse it.**\n\n"
                "Or explore the other tabs for temporal charts and model comparison."
            )
            # Show top fraudulent transactions
            top_fraud_idx = probs[:, 1].topk(10).indices.tolist()
            rows = []
            for idx in top_fraud_idx:
                tx_id_str = str(data.tx_ids[idx]) if hasattr(data, "tx_ids") else str(idx)
                rows.append({
                    "Rank": len(rows) + 1,
                    "Transaction ID": tx_id_str,
                    "Fraud Probability": f"{probs[idx, 1]:.4f}",
                    "Time Step": int(data.time_step[idx].item()),
                    "Ground Truth": {1: "🔴 Illicit", 0: "🟢 Licit", -1: "❓ Unknown"}.get(
                        int(data.y[idx].item()), "Unknown"
                    ),
                })
            import pandas as pd
            st.markdown("#### 🏆 Top-10 Most Suspicious Transactions")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ---- Tab 2: Temporal Overview ----
    with tab2:
        st.markdown("#### 📅 Fraud Probability Over Time")
        render_temporal_chart(data, probs)

        # Per time-step distribution
        ts_arr = data.time_step.numpy()
        y_arr  = data.y.numpy()
        ts_data = []
        for t in sorted(set(ts_arr.tolist())):
            t_mask = ts_arr == t
            n_illicit = int((y_arr[t_mask] == 1).sum())
            n_licit   = int((y_arr[t_mask] == 0).sum())
            ts_data.append({"Time Step": t, "Illicit": n_illicit, "Licit": n_licit})

        import pandas as pd
        ts_df = pd.DataFrame(ts_data)
        fig = px.area(
            ts_df, x="Time Step", y=["Illicit", "Licit"],
            color_discrete_map={"Illicit": "#E84855", "Licit": "#2DCC70"},
            title="Transaction Label Counts per Time Step",
        )
        fig.update_layout(
            paper_bgcolor="#1E2330", plot_bgcolor="#1E2330",
            font_color="#E8ECEF", height=350,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ---- Tab 3: Model Comparison ----
    with tab3:
        st.markdown("#### 📊 Baseline vs. ETGT-FRD Comparison")
        render_comparison_table(cfg)

        # Load ablation if available
        ablation_path = Path(cfg["paths"]["results"]) / "ablation_results.json"
        if ablation_path.exists():
            st.markdown("#### 🔬 Ablation Study")
            with open(ablation_path) as f:
                ablation = json.load(f)
            import pandas as pd
            ab_rows = [
                {
                    "Configuration": k,
                    "F1-Illicit": f"{v.get('f1_illicit', 0):.4f}",
                    "AUC-ROC": f"{v.get('roc_auc', 0):.4f}",
                }
                for k, v in ablation.items()
            ]
            st.dataframe(pd.DataFrame(ab_rows), use_container_width=True, hide_index=True)

    # ---- Tab 4: About ----
    with tab4:
        st.markdown(
            """
## ETGT-FRD: Architecture Summary

| Component | Description |
|-----------|-------------|
| **Temporal Encoding** | Multi-scale wavelet (Daubechies-4) decomposition of time-step indicator vectors |
| **Graph Backbone** | Temporal Graph Transformer with edge-feature-enhanced attention scores |
| **Loss Function** | Focal Loss (α=0.25, γ=2.0) to handle 9:1 class imbalance |
| **XAI** | Attention maps · Captum IG · GNNExplainer · PGExplainer · Fraud Ring Explainer |
| **Fraud Ring** | Louvain community detection on attention-weighted ego-subgraphs + NL generation |

## Dataset: Elliptic Bitcoin Dataset

- 203,769 transactions across 49 time-steps
- 234,355 directed payment edges
- Labels: ~2% illicit, ~21% licit, ~77% unknown

## Research Contact

REVA University Mini Project — Aneesh
            """
        )


if __name__ == "__main__":
    main()
