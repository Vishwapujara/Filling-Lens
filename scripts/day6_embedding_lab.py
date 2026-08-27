"""Day 6 checkpoint experiment: embed 20 real sentences pulled from our ingested
filings, plot a cosine-similarity heatmap, and write up where bge-small-en-v1.5
works and where it fails on financial language.

Run: python scripts/day6_embedding_lab.py
Writes: docs/experiments/assets/01_embedding_heatmap.png
"""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from filinglens.index.embedder import embed

# label -> (source, text). "source" is the real chunk_id, or "(hand-written paraphrase)"
# for the one sentence we authored ourselves as a jargon-bridging probe.
SENTENCES = {
    "NVDA-competition": ("NVDA_2026_section_aware_021",
        "Competition could adversely impact our market share and financial results."),
    "AMD-competition": ("AMD_2025_section_aware_026",
        "The markets in which our products are sold are highly competitive and rapidly evolving."),
    "XOM-competition": ("XOM_2025_section_aware_000",
        "The energy and petrochemical industries are highly competitive, both within the industries "
        "and also with other industries in supplying the energy, fuel, and chemical needs of "
        "industrial and individual consumers."),
    "NFLX-competition": ("NFLX_2025_section_aware_004",
        "If we are unable to successfully compete with current and new competitors in providing "
        "compelling content, retaining our existing members and attracting new members, our business "
        "will be adversely affected."),
    "AMD-foundry-1": ("AMD_2025_section_aware_037",
        "We utilize third-party wafer foundries to fabricate the silicon wafers for all of our products."),
    "AMD-foundry-2": ("AMD_2025_section_aware_042",
        "Moreover, we rely on TSMC, UMC and our other foundries to produce wafers with competitive "
        "performance attributes for our IC products."),
    "NVDA-supply-chain": ("NVDA_2026_section_aware_027",
        "Geopolitical tensions in regions where we rely on suppliers, contract manufacturers, and "
        "assembly partners that are critical to our supply continuity, could have a material adverse "
        "impact on us."),
    "NVDA-RD-dollar": ("NVDA_2026_section_aware_001",
        "We have invested over $76.7 billion in research and development since our inception, "
        "yielding inventions that are essential to modern computing."),
    "NVDA-H20-charge-dollar": ("NVDA_2026_section_aware_014",
        "As a result of these requirements, we incurred a $4.5 billion charge in the first quarter of "
        "fiscal year 2026 associated with H20 for excess inventory and purchase obligations, as the "
        "demand for H20 products diminished."),
    "WMT-scale-numbers": ("WMT_2026_section_aware_000",
        "Each week, we serve approximately 280 million customers who visit more than 10,900 stores in "
        "19 countries and through our numerous eCommerce websites and mobile applications."),
    "WMT-mission": ("WMT_2026_section_aware_000",
        "Through innovation, we strive to continuously improve a customer-centric experience that "
        "seamlessly integrates our eCommerce and retail stores in an omnichannel offering that saves "
        "time for our customers."),
    "JPM-business": ("JPM_2025_section_aware_000",
        "The Firm is a leader in investment banking, financial services for consumers and small "
        "businesses, commercial banking, financial transaction processing and asset management."),
    "JPM-legal-jargon": ("JPM_2025_section_aware_000",
        "JPMorganChase's principal bank subsidiary is JPMorgan Chase Bank, National Association "
        "(\"JPMorgan Chase Bank, N.A.\"), a national banking association with U.S."),
    "JPM-legal-PARAPHRASE": ("(hand-written paraphrase, not sourced from the filing)",
        "JPMorgan's biggest bank is called JPMorgan Chase Bank, and it's a nationally chartered U.S. bank."),
    "PFE-mission-1": ("PFE_2025_section_aware_000",
        "We seek to enhance the value of our medicines and vaccines and actively engage in dialogues "
        "about how we can best work with patients, physicians and payors to prevent and treat disease "
        "and improve outcomes."),
    "PFE-mission-2": ("PFE_2025_section_aware_000",
        "We are committed to fulfilling our purpose: Breakthroughs that change patients' lives."),
    "TSLA-segment-abstract": ("TSLA_2025_section_aware_000",
        "The automotive segment includes the design, development, manufacturing, sales and leasing of "
        "high-performance fully electric vehicles as well as sales of automotive regulatory credits."),
    "TSLA-product-concrete": ("TSLA_2025_section_aware_000",
        "Model Y is a compact sport utility vehicle (\"SUV\") built on the Model 3 platform with "
        "seating for up to seven adults."),
    "AAPL-business": ("AAPL_2025_section_aware_000",
        "The Company designs, manufactures and markets smartphones, personal computers, tablets, "
        "wearables and accessories, and sells a variety of related services."),
    "MSFT-azure-driver": ("MSFT_2025_section_aware_005",
        "Azure revenue is mainly affected by infrastructure-as-a-service and platform-as-a-service "
        "consumption-based services."),
}

# Sequential blue ramp, light -> dark (dataviz skill reference palette).
BLUE_RAMP = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
    "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
]


def main():
    labels = list(SENTENCES.keys())
    texts = [SENTENCES[label][1] for label in labels]

    vectors = embed(texts)  # already L2-normalized (see embeddings.py)
    sim = vectors @ vectors.T

    n = len(labels)
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)

    fig, ax = plt.subplots(figsize=(13, 11), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    im = ax.imshow(sim, cmap=cmap, vmin=0.0, vmax=1.0)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=8, color="#0b0b0b")
    ax.set_yticklabels(labels, fontsize=8, color="#0b0b0b")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(n):
        for j in range(n):
            value = sim[i, j]
            text_color = "#ffffff" if value > 0.55 else "#0b0b0b"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6, color=text_color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("cosine similarity", color="#52514e")
    cbar.ax.tick_params(labelcolor="#52514e")

    ax.set_title("bge-small-en-v1.5 cosine similarity — 20 sentences from real 10-K filings",
                  fontsize=12, color="#0b0b0b", pad=14)
    fig.tight_layout()

    from filinglens.config import ROOT_DIR
    out_path = ROOT_DIR / "docs" / "experiments" / "assets" / "01_embedding_heatmap.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Saved heatmap to {out_path}")

    # Print the highest and lowest similarity pairs (excluding the diagonal) so the
    # write-up's observations are drawn from actual numbers, not eyeballed.
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((sim[i, j], labels[i], labels[j]))
    pairs.sort(reverse=True)

    print("\nTop 8 most similar pairs:")
    for value, a, b in pairs[:8]:
        print(f"  {value:.3f}  {a}  <->  {b}")

    print("\nBottom 8 least similar pairs:")
    for value, a, b in pairs[-8:]:
        print(f"  {value:.3f}  {a}  <->  {b}")


if __name__ == "__main__":
    main()
