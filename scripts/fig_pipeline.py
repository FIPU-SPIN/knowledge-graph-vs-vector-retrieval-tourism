"""Figure: overview of the five grounding systems.

Output: figures/fig_pipeline.png (800 DPI).
Run from the paper folder:  python scripts/fig_pipeline.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

OUT = Path(__file__).resolve().parent.parent / "figures" / "fig_pipeline.png"

# Okabe-Ito based light tints (colorblind-safe); black text on all of them.
C_LLM = "#F7D69A"   # LLM call (orange tint)
C_RET = "#B7DDF2"   # retrieval models: embedder / reranker (sky-blue tint)
C_KG = "#A6DCC8"    # knowledge-graph code, no LLM (bluish-green tint)
C_CAT = "#DCDCDC"   # fixed context (grey)
EDGE = "#333333"

FS_BOX = 17
FS_NAME = 18

fig, ax = plt.subplots(figsize=(12, 6.6))
ax.set_xlim(0, 100)
ax.set_ylim(-5, 62)
ax.axis("off")

# Column positions (x0, x1)
NAME_RIGHT = 15.5
A = (17, 37)
B = (40, 60)
C = (63, 83)
ANS = (86.5, 100)
H = 9.2                              # box height
ROWS = [56, 44.5, 33, 21.5, 10]      # row centres (y)


def box(x0, x1, yc, text, color, h=H):
    ax.add_patch(FancyBboxPatch((x0, yc - h / 2), x1 - x0, h,
                                boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=1.4, edgecolor=EDGE,
                                facecolor=color))
    ax.text((x0 + x1) / 2, yc, text, ha="center", va="center",
            fontsize=FS_BOX, linespacing=1.15)


def arrow(x0, x1, y):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color=EDGE,
                                mutation_scale=18))


names = ["Vector RAG", "Full\ncatalogue", "KG-RAG",
         "Hybrid\nF→R", "Hybrid\nR→V"]
for yc, n in zip(ROWS, names):
    ax.text(NAME_RIGHT, yc, n, ha="right", va="center", fontsize=FS_NAME,
            fontweight="bold", linespacing=1.1)

# Row 1: vector RAG
y = ROWS[0]
box(*A, y, "Dense search:\ntop-40 chunks", C_RET)
box(*B, y, "Cross-encoder\nrerank", C_RET)
box(*C, y, "Top-10\nvenues", C_RET)
# Row 2: full catalogue
y = ROWS[1]
box(A[0], C[1], y, "All 298 venue cards in every prompt (no retrieval)", C_CAT)
# Row 3: KG-RAG
y = ROWS[2]
box(*A, y, "LLM plan:\nJSON filter", C_LLM)
box(*B, y, "KG query\n(code)", C_KG)
box(*C, y, "Top-10\nby rating", C_KG)
# Row 4: hybrid filter -> rank
y = ROWS[3]
box(*A, y, "LLM plan:\nJSON filter", C_LLM)
box(*B, y, "Keep KG\nmatches only", C_KG)
box(*C, y, "Rank by dense\n+ rerank", C_RET)
# Row 5: hybrid rank -> verify
y = ROWS[4]
box(*A, y, "LLM plan:\nJSON filter", C_LLM)
box(*B, y, "Vector\ncandidates", C_RET)
box(*C, y, "KG check:\ndrop “no”", C_KG)

for yc in ROWS:
    if yc != ROWS[1]:
        arrow(A[1], B[0], yc)
        arrow(B[1], C[0], yc)
    arrow(C[1], ANS[0], yc)

# Shared answer step
top, bot = ROWS[0] + H / 2, ROWS[-1] - H / 2
ax.add_patch(FancyBboxPatch((ANS[0], bot), ANS[1] - ANS[0], top - bot,
                            boxstyle="round,pad=0,rounding_size=1.2",
                            linewidth=1.4, edgecolor=EDGE, facecolor=C_LLM))
ax.text((ANS[0] + ANS[1]) / 2, (top + bot) / 2,
        "Answer\nstep\n\nsame\ncards\nand\nprompt\n\nJSON,\n≤ 5\nvenues",
        ha="center", va="center", fontsize=FS_BOX, linespacing=1.15)

# Legend
handles = [Patch(facecolor=c, edgecolor=EDGE, label=lab) for c, lab in
           [(C_LLM, "LLM call"), (C_RET, "Embedder / reranker"),
            (C_KG, "Knowledge graph (code)"), (C_CAT, "Fixed context")]]
ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.03),
          ncol=4, frameon=False, fontsize=FS_BOX, handlelength=1.4,
          columnspacing=1.4, handletextpad=0.5)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=800, bbox_inches="tight", pad_inches=0.05)
print("saved", OUT)
