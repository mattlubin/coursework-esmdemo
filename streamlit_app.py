import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = Path(__file__).resolve().parent / "data"
STANDARD_AAS = list("ACDEFGHIKLMNPQRSTVWY")

AA_NAMES = {
    "A": "Alanine", "C": "Cysteine", "D": "Aspartate", "E": "Glutamate",
    "F": "Phenylalanine", "G": "Glycine", "H": "Histidine", "I": "Isoleucine",
    "K": "Lysine", "L": "Leucine", "M": "Methionine", "N": "Asparagine",
    "P": "Proline", "Q": "Glutamine", "R": "Arginine", "S": "Serine",
    "T": "Threonine", "V": "Valine", "W": "Tryptophan", "Y": "Tyrosine",
}

TRACE_COLORS = [
    "#4a90d9", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6",
    "#1abc9c", "#e67e22", "#3498db", "#e91e63", "#00bcd4",
    "#8bc34a", "#ff5722", "#607d8b", "#795548", "#cddc39",
    "#673ab7", "#009688", "#ff9800", "#2196f3", "#4caf50",
    "#f44336", "#00897b", "#5c6bc0", "#ef5350", "#66bb6a",
    "#ffa726", "#ab47bc",
]

st.set_page_config(
    page_title="ESM-2 Protein Explorer",
    layout="wide",
)


@st.cache_data
def load_index():
    index_path = DATA_DIR / "proteins.json"
    if not index_path.exists():
        return None
    with open(index_path) as f:
        return json.load(f)


@st.cache_data
def load_protein(uniprot_id):
    path = DATA_DIR / f"{uniprot_id}.json"
    with open(path) as f:
        return json.load(f)


index = load_index()

if index is None or not index.get("proteins"):
    st.error("No data found. Run the pipeline scripts first (01 through 03).")
    st.stop()

proteins = index["proteins"]
protein_labels = {f"{p['protein_name']} ({p['id']})": p["id"] for p in proteins}
label_list = list(protein_labels.keys())

# ── Sidebar: protein selection ──────────────────────────────────────────────

st.sidebar.markdown("## Protein Selection")

st.sidebar.markdown("**Line plots** (compare multiple)")
lineplot_ids = []
for label in label_list:
    uid = protein_labels[label]
    checked = st.sidebar.checkbox(label, value=(label == label_list[0]), key=f"lp_{uid}")
    if checked:
        lineplot_ids.append(uid)

st.sidebar.markdown("---")
st.sidebar.markdown("**Heatmap** (one protein)")
heatmap_label = st.sidebar.selectbox(
    "Protein for heatmap",
    label_list,
    index=0,
    label_visibility="collapsed",
)

heatmap_id = protein_labels[heatmap_label]

# ── Landing: title + intro ──────────────────────────────────────────────────

st.markdown("# What Can AI Tell Us About the Building Blocks of Life?")

st.markdown(
    "Proteins are molecular machines — long chains of **amino acids** that fold into precise shapes "
    "and carry out nearly every function in a living cell. There are 20 types of amino acid, each "
    "represented by a single letter (M for Methionine, G for Glycine, and so on). The order of these "
    "letters is a protein's **sequence**, and evolution has been editing these sequences for billions of years."
)
st.markdown(
    "In 2022, Meta AI released **ESM-2**, a language model trained on over 250 million protein sequences "
    "from organisms across the entire tree of life — bacteria, archaea, plants, animals, fungi, and more. "
    "Just as a language model trained on millions of books learns the rules of grammar, ESM-2 learned the "
    "\"grammar\" of proteins: which amino acids tend to appear together, which positions tolerate substitutions, "
    "and which ones are absolutely essential."
)
st.markdown(
    "This explorer lets you see what ESM-2 learned. For each of the 27 proteins below, we took a **reference "
    "sequence** from a specific organism (like *E. coli* or *Homo sapiens*), masked each amino acid one at a "
    "time, and asked the model: *\"What do you think belongs here?\"* The results reveal which parts of a "
    "protein are **locked in by evolution** and which parts have room to vary."
)

# ── Protein catalog table ───────────────────────────────────────────────────

st.markdown("---")
st.markdown("## The 27 Proteins")
st.markdown(
    "These proteins were chosen to span the **tree of life** — from ancient molecular machinery shared by all "
    "living things, to specialized proteins found only in bacteria, archaea, or complex eukaryotic organisms. "
    "They range from tiny (Histone H4, just 103 amino acids) to large (Aconitate hydratase, 865 amino acids), "
    "and from ultra-conserved (Ubiquitin is almost identical across all eukaryotes) to moderately variable (Hemoglobin "
    "has adapted to each species' oxygen needs)."
)

df_catalog = pd.DataFrame([{
    "Protein": p["protein_name"],
    "Organism": p["organism"],
    "Domain": p["domain"],
    "Length": p["sequence_length"],
    "UniProt": p["id"],
} for p in proteins])

st.dataframe(
    df_catalog,
    use_container_width=True,
    hide_index=True,
    height=400,
)

# ── Display options (main body) ─────────────────────────────────────────────

st.markdown("---")
st.markdown("## Explore")

opt_col1, opt_col2, opt_col3 = st.columns(3)

with opt_col1:
    entropy_mode = st.radio(
        "Entropy scale",
        ["Normalized (0–1)", "Raw (bits)"],
        help="Normalized scales entropy so 0 = fully predictable and 1 = completely random. Raw shows the information-theoretic value in bits.",
        horizontal=True,
    )

with opt_col2:
    x_axis_mode = st.radio(
        "X-axis",
        ["Absolute position", "Relative (% of length)"],
        help="Relative mode scales every protein to 0–100%, making it easier to compare proteins of different lengths side by side.",
        horizontal=True,
    )

with opt_col3:
    show_heatmap = st.toggle("Show full distribution heatmap", value=True)

use_relative = x_axis_mode == "Relative (% of length)"

st.markdown(
    "**Quick guide to reading the charts**\n\n"
    "- **Low entropy** = the AI is very confident about what amino acid belongs there — this position is critical and highly conserved\n"
    "- **High entropy** = many different amino acids could fit — this position is flexible and tolerates variation\n"
    "- **High confidence** = the natural amino acid is exactly what the AI expects to see\n"
    "- **Low confidence** = the natural amino acid surprised the AI — possibly a unique adaptation in this organism"
)

# ── Load data for selected proteins ─────────────────────────────────────────

if not lineplot_ids:
    st.info("Select at least one protein in the sidebar to see the line plots.")
    st.stop()

loaded = {}
for uid in set(lineplot_ids + [heatmap_id]):
    loaded[uid] = load_protein(uid)

meta_by_id = {p["id"]: p for p in proteins}

# ── Summary metrics (for first lineplot protein) ────────────────────────────

if len(lineplot_ids) == 1:
    uid = lineplot_ids[0]
    d = loaded[uid]
    m = meta_by_id[uid]

    st.markdown(f"### {m['protein_name']}")
    st.markdown(
        f"The reference sequence comes from **{m['organism']}** ({m['domain']}), "
        f"{m['sequence_length']} amino acids long. "
        f"[View on UniProt →](https://www.uniprot.org/uniprot/{m['id']})"
    )
    st.markdown(
        f"ESM-2 draws on patterns learned from **every known version of this protein** — "
        f"and millions of other proteins — across all sequenced organisms. "
        f"Below, you can see how its predictions line up against the actual {m['organism']} sequence."
    )

    mean_entropy_norm = np.mean([r["esm2_entropy_norm"] for r in d["residues"]])
    mean_wt_prob = np.mean([r["esm2_wt_prob"] for r in d["residues"]])
    min_wt_prob_r = min(d["residues"], key=lambda r: r["esm2_wt_prob"])
    min_entropy_r = min(d["residues"], key=lambda r: r["esm2_entropy"])

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Avg. AI Confidence", f"{mean_wt_prob:.1%}",
               help="Average probability the AI assigned to the actual amino acid across all positions")
    mc2.metric("Avg. Flexibility", f"{mean_entropy_norm:.1%}",
               help="Average normalized entropy — higher means more positions could accept substitutions")
    mc3.metric("Most Locked-In", f"Pos {min_entropy_r['position']} ({min_entropy_r['wt_aa']})",
               help="The position where the AI was most certain only one amino acid could work")
    mc4.metric("Most Surprising", f"Pos {min_wt_prob_r['position']} ({min_wt_prob_r['wt_aa']})",
               help="The position where the natural amino acid most surprised the AI")
else:
    st.markdown(f"### Comparing {len(lineplot_ids)} proteins")
    st.markdown("Each protein's reference sequence comes from a specific organism. "
                "The line plots below overlay all selected proteins so you can compare their entropy and confidence profiles.")

    comparison_rows = []
    for uid in lineplot_ids:
        d = loaded[uid]
        m = meta_by_id[uid]
        residues = d["residues"]
        mean_wt = np.mean([r["esm2_wt_prob"] for r in residues])
        mean_ent = np.mean([r["esm2_entropy_norm"] for r in residues])
        min_ent_r = min(residues, key=lambda r: r["esm2_entropy"])
        min_wt_r = min(residues, key=lambda r: r["esm2_wt_prob"])
        comparison_rows.append({
            "Protein": m["protein_name"],
            "Organism": m["organism"],
            "Length": m["sequence_length"],
            "Avg. AI Confidence": mean_wt,
            "Avg. Flexibility": mean_ent,
            "Most Locked-In": f"Pos {min_ent_r['position']} ({min_ent_r['wt_aa']})",
            "Most Surprising": f"Pos {min_wt_r['position']} ({min_wt_r['wt_aa']})",
        })

    df_compare = pd.DataFrame(comparison_rows)
    st.dataframe(
        df_compare.style.format({"Avg. AI Confidence": "{:.1%}", "Avg. Flexibility": "{:.1%}"}),
        use_container_width=True, hide_index=True,
    )

st.markdown("")

# ── Multi-protein line plots ────────────────────────────────────────────────

st.markdown("### How Predictable Is Each Position?")
st.caption(
    "Each line shows how uncertain the AI was at each position along the protein. "
    "**Valleys** mark critical, conserved sites. **Peaks** mark flexible regions."
)

fig_entropy = go.Figure()
for i, uid in enumerate(lineplot_ids):
    d = loaded[uid]
    m = meta_by_id[uid]
    residues = d["residues"]
    color = TRACE_COLORS[i % len(TRACE_COLORS)]

    if entropy_mode == "Normalized (0–1)":
        y_vals = [r["esm2_entropy_norm"] for r in residues]
    else:
        y_vals = [r["esm2_entropy"] for r in residues]

    if use_relative:
        x_vals = [r["position"] / len(residues) * 100 for r in residues]
    else:
        x_vals = [r["position"] for r in residues]

    hover = [
        f"{m['protein_name']}<br>Position {r['position']}/{len(residues)}<br>"
        f"Amino acid: {r['wt_aa']} ({AA_NAMES[r['wt_aa']]})<br>"
        f"Entropy: {y:.3f}<br>WT Prob: {r['esm2_wt_prob']:.1%}"
        for r, y in zip(residues, y_vals)
    ]

    fig_entropy.add_trace(go.Scatter(
        x=x_vals, y=y_vals, mode="lines",
        name=f"{m['protein_name']} ({uid})",
        line=dict(color=color, width=1.5),
        hovertext=hover, hoverinfo="text",
    ))

entropy_label = "Normalized Entropy (0–1)" if entropy_mode == "Normalized (0–1)" else "Entropy (bits)"
x_label = "Relative position (% of sequence)" if use_relative else "Position along the protein chain"

fig_entropy.update_layout(
    xaxis_title=x_label,
    yaxis_title=entropy_label,
    height=400, margin=dict(t=20, b=40),
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    xaxis_ticksuffix="%" if use_relative else "",
)
st.plotly_chart(fig_entropy, use_container_width=True)

# ── WT probability chart (multi-protein) ────────────────────────────────────

st.markdown("### Did the AI Predict the Natural Amino Acid?")
st.caption(
    "The probability the AI assigned to the amino acid that actually exists at each position. "
    "**High values** = the AI expected exactly this. **Dips** = the natural choice surprised the model."
)

fig_wt = go.Figure()
for i, uid in enumerate(lineplot_ids):
    d = loaded[uid]
    m = meta_by_id[uid]
    residues = d["residues"]
    color = TRACE_COLORS[i % len(TRACE_COLORS)]

    y_vals = [r["esm2_wt_prob"] for r in residues]

    if use_relative:
        x_vals = [r["position"] / len(residues) * 100 for r in residues]
    else:
        x_vals = [r["position"] for r in residues]

    hover = [
        f"{m['protein_name']}<br>Position {r['position']}/{len(residues)}<br>"
        f"Amino acid: {r['wt_aa']} ({AA_NAMES[r['wt_aa']]})<br>"
        f"AI probability: {r['esm2_wt_prob']:.1%}<br>Entropy: {r['esm2_entropy']:.3f} bits"
        for r in residues
    ]

    fig_wt.add_trace(go.Scatter(
        x=x_vals, y=y_vals, mode="lines",
        name=f"{m['protein_name']} ({uid})",
        line=dict(color=color, width=1.5),
        hovertext=hover, hoverinfo="text",
    ))

fig_wt.update_layout(
    xaxis_title=x_label,
    yaxis_title="Probability of natural amino acid",
    yaxis_tickformat=".0%",
    height=400, margin=dict(t=20, b=40),
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    xaxis_ticksuffix="%" if use_relative else "",
)
st.plotly_chart(fig_wt, use_container_width=True)

# ── Heatmap (single protein) ────────────────────────────────────────────────

if show_heatmap:
    hm_data = loaded[heatmap_id]
    hm_meta = meta_by_id[heatmap_id]
    hm_residues = hm_data["residues"]
    hm_seq_len = len(hm_residues)

    st.markdown("---")
    st.markdown(f"### Full Amino Acid Distribution: {hm_meta['protein_name']}")
    st.caption(
        f"The heatmap below shows ESM-2's complete prediction for **{hm_meta['protein_name']}** "
        f"from *{hm_meta['organism']}* — the probability assigned to each of the 20 amino acids "
        f"at every position. Bright cells = strong fit. Use the slider to zoom in."
    )

    hm_range = st.slider(
        "Position range for heatmap",
        1, hm_seq_len, (1, hm_seq_len),
        help="Drag the handles to focus on a specific region.",
    )

    hm_start, hm_end = hm_range
    hm_slice = hm_residues[hm_start - 1 : hm_end]
    hm_positions = [r["position"] for r in hm_slice]

    aa_labels = [f"{aa} ({AA_NAMES[aa]})" for aa in STANDARD_AAS]
    heatmap_matrix = np.zeros((20, len(hm_slice)))
    for j, r in enumerate(hm_slice):
        for k, aa in enumerate(STANDARD_AAS):
            heatmap_matrix[k, j] = r["esm2_distribution"].get(aa, 0.0)

    fig_heat = go.Figure(data=go.Heatmap(
        z=heatmap_matrix,
        x=hm_positions,
        y=aa_labels,
        colorscale="Blues",
        colorbar=dict(title="Probability"),
        hovertemplate="Position %{x}<br>%{y}<br>Probability: %{z:.3f}<extra></extra>",
    ))
    fig_heat.update_layout(
        xaxis_title="Position along the protein chain",
        yaxis_title="Amino Acid",
        height=550, margin=dict(t=20, b=40),
    )
    st.plotly_chart(fig_heat, use_container_width=True)

# ── Top-N tables (for heatmap protein) ──────────────────────────────────────

st.markdown("---")
detail_id = heatmap_id if show_heatmap else lineplot_ids[0]
detail_data = loaded[detail_id]
detail_meta = meta_by_id[detail_id]

st.markdown(f"### Notable Positions: {detail_meta['protein_name']}")
st.markdown(
    "These tables highlight the extremes — positions where the AI was most decisive or most surprised."
)

df_all = pd.DataFrame([{
    "Position": r["position"],
    "Amino Acid": f"{r['wt_aa']} ({AA_NAMES[r['wt_aa']]})",
    "AI Confidence": r["esm2_wt_prob"],
    "Entropy (bits)": r["esm2_entropy"],
    "Flexibility": r["esm2_entropy_norm"],
} for r in detail_data["residues"]])

tab1, tab2 = st.tabs([
    "Most Critical Positions",
    "Most Surprising Positions",
])

with tab1:
    st.markdown(
        "**Lowest entropy** — the AI is nearly certain only one amino acid can work at these positions. "
        "In biology, these tend to be structurally or functionally essential. A mutation here would likely "
        "break the protein."
    )
    st.dataframe(
        df_all.nsmallest(10, "Entropy (bits)")
        .reset_index(drop=True)
        .style.format({"AI Confidence": "{:.1%}", "Flexibility": "{:.1%}", "Entropy (bits)": "{:.3f}"}),
        use_container_width=True, hide_index=True,
    )

with tab2:
    st.markdown(
        "**Lowest AI confidence** — the natural amino acid at these positions isn't what the model expected, "
        "given the surrounding context. These may represent unique evolutionary adaptations, species-specific "
        "tweaks, or functional specializations that set this organism's version of the protein apart."
    )
    st.dataframe(
        df_all.nsmallest(10, "AI Confidence")
        .reset_index(drop=True)
        .style.format({"AI Confidence": "{:.1%}", "Flexibility": "{:.1%}", "Entropy (bits)": "{:.3f}"}),
        use_container_width=True, hide_index=True,
    )

# ── Footer ───────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "*Analysis powered by [ESM-2](https://github.com/facebookresearch/esm) (650M parameters) from Meta AI. "
    "Reference sequences from [UniProt](https://www.uniprot.org). "
    "For each protein, every position was independently masked and the model's full probability distribution "
    "was recorded.*"
)
