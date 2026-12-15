"""Draw the manuscript figures from results/panoramic/paper_analysis.json (aggregates only).

    uv run --no-project --with matplotlib python scripts/make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "results" / "panoramic" / "paper_analysis.json").read_text())
OUT = ROOT / "paper" / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#dddddd"
COLOR = {"mg15": "#257de0", "mg2": "#f47230", "cnn": "#00b894"}
MARK = {"mg15": "o", "mg2": "s", "cnn": "D"}
HOME, MOPG, DOPG = "panoradent:test", "mopg7:all", "dentalopg:all"
plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "pdf.fonttype": 42, "ps.fonttype": 42})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, options in (("png", {"dpi": 600}), ("eps", {}), ("pdf", {"metadata": {"CreationDate": None}})):
        fig.savefig(OUT / f"{name}.{suffix}", facecolor="white", **options)
    plt.close(fig)


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def study_flow():
    fig, ax = plt.subplots(figsize=(7.1, 3.7))
    ax.set(xlim=(0, 100), ylim=(0, 53))
    ax.axis("off")

    def box(x, y, w, h, title, body, edge=MUTED):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", facecolor="white",
                                    edgecolor=edge, linewidth=1.2))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", weight="bold", fontsize=8)
        ax.text(x + w / 2, y + h - 5.2, body, ha="center", va="top", fontsize=7, linespacing=1.4)

    def arrow(start, end):
        ax.annotate("", end, start, arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1, "shrinkA": 0, "shrinkB": 0})

    box(25, 42, 50, 10.5, "PanoraDent (1,295 radiographs, two hospitals)",
        "Boxes reduced to seven image-level findings\nTraining 915, validation 191, test 189")
    box(2, 22, 29, 13, "MedGemma 1.5 4B", "QLoRA, three epochs\nLowest validation loss kept\nThree seeds", COLOR["mg15"])
    box(35.5, 22, 29, 13, "MedGemma 2 E4B", "QLoRA, three epochs\nLowest validation loss kept\nThree seeds", COLOR["mg2"])
    box(69, 22, 29, 13, "ResNet-50", "All layers trained, 20 epochs\nHighest validation AUROC kept\nThree seeds", COLOR["cnn"])
    for x in (16.5, 50, 83.5):
        ax.plot([x, x], [38.5, 38.5], color=MUTED)
        arrow((x, 38.5), (x, 35))
        ax.plot([x, x], [22, 18], color=MUTED, lw=1)
        arrow((x, 18), (x, 14))
    ax.plot([50, 50], [42, 38.5], color=MUTED, lw=1)
    ax.plot([16.5, 83.5], [38.5, 38.5], color=MUTED, lw=1)
    ax.plot([16.5, 83.5], [18, 18], color=MUTED, lw=1)
    box(2, 1, 29, 13, "In-domain test", "PanoraDent test split\n189 radiographs\nSeven findings")
    box(35.5, 1, 29, 13, "External test 1", "MOPG-7, four centres\n1,941 radiographs\nThree findings")
    box(69, 1, 29, 13, "External test 2", "DentalOPG, centres not stated\n1,525 radiographs\nThree findings")
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    save(fig, "fig1_study_flow")


def balanced_accuracy():
    shared = DATA["shared_findings"]
    names = {"mg15": "MedGemma 1.5 4B", "mg2": "MedGemma 2 E4B", "cnn": "ResNet-50", "half": "ResNet-50, threshold 0.5"}
    rows = [("mg15", "zero", "MedGemma 1.5, zero-shot"), ("mg2", "zero", "MedGemma 2, zero-shot"),
            ("mg15", "tuned", "MedGemma 1.5, fine-tuned"), ("mg2", "tuned", "MedGemma 2, fine-tuned"),
            ("cnn", "tuned", "ResNet-50,\nvalidation thresholds"), ("cnn", "half", "ResNet-50,\nthreshold 0.5")]

    def seven(model, kind):
        b, k = DATA["sets"][HOME], "balanced_accuracy"
        if model == "cnn":
            c, tail = b["cnn"], "_threshold_0.5" if kind == "half" else ""
            return c["seed_mean" + tail][k], [v[k]["estimate"] for v in c["per_seed" + tail].values()]
        m = b["models"][model]
        return (m["zero_shot"][k], []) if kind == "zero" else (
            m["seed_mean"][k], [v[k]["estimate"] for v in m["per_seed"].values()])

    def three(spec):
        def get(model, kind):
            name = names["half" if kind == "half" else model]
            if kind == "zero":
                return shared["zero_shot_balanced_accuracy"][name][spec], []
            return shared["models"][name]["balanced_accuracy"][spec], list(
                shared["per_seed_balanced_accuracy"][name][spec].values())
        return get

    panels = [("a  PanoraDent test\nseven findings", seven), ("b  PanoraDent test\nthree shared findings", three(HOME)),
              ("c  MOPG-7\nthree shared findings", three(MOPG)), ("d  DentalOPG\nthree shared findings", three(DOPG))]
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 3.6), sharex=True, sharey=True)
    for ax, (title, get) in zip(axes, panels):
        style(ax)
        ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=(0, (3, 2)))
        for y, (model, kind, _) in enumerate(rows):
            value, seeds = get(model, kind)
            low, high = value["ci95"]
            ax.plot([low, high], [y, y], color=COLOR[model], linewidth=2, solid_capstyle="round")
            ax.plot(value["estimate"], y, MARK[model], markersize=6.5, color=COLOR[model],
                    markerfacecolor="white" if kind == "zero" else COLOR[model], markeredgewidth=1.4)
            ax.plot(seeds, [y + 0.27] * len(seeds), "|", color=INK, markersize=5, markeredgewidth=0.9)
            ax.text(max(high, *seeds, 0.5) + 0.013 if seeds else high + 0.013, y, f"{value['estimate']:.2f}", va="center", fontsize=7)
        ax.set_title(title, loc="left", fontsize=8, linespacing=1.4)
        ax.set(xlim=(0.46, 0.85), xticks=[0.5, 0.6, 0.7, 0.8])
    axes[0].set_yticks(range(len(rows)), [r[2] for r in rows])
    axes[0].set_ylim(len(rows) - 0.4, -0.6)
    fig.supxlabel("Balanced accuracy (dashed line: chance)", fontsize=8, y=0.09)
    handles = [Line2D([], [], color=MUTED, marker="o", lw=2, label="Estimate with 95% CI"),
               Line2D([], [], color=INK, marker="|", lw=0, label="Each training seed")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7.5)
    fig.subplots_adjust(left=0.225, right=0.99, top=0.87, bottom=0.21, wspace=0.08)
    save(fig, "fig2_balanced_accuracy")


def shuffled_control():
    control = DATA["shuffled_control"]
    specs = [s for s in (HOME, "mopg7:test") if s in control]
    label = {HOME: "PanoraDent test", "mopg7:test": "MOPG-7 test"}
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True)
    for ax, metric, title in zip(axes, ("balanced_accuracy", "macro_f1"), ("a  Balanced accuracy", "b  Macro-F1")):
        style(ax)
        ticks, y = [], 0
        for spec in specs:
            for model, name in (("mg15", "MedGemma 1.5"), ("mg2", "MedGemma 2")):
                r = control[spec][model]
                for arm in ("shuffled", "matched"):
                    v, offset = r[arm][metric], 0.14 if arm == "shuffled" else -0.14
                    ax.plot(v["ci95"], [y + offset] * 2, color=COLOR[model], linewidth=2, solid_capstyle="round")
                    ax.plot(v["estimate"], y + offset, MARK[model], color=COLOR[model], markersize=6.5, markeredgewidth=1.4,
                            markerfacecolor=COLOR[model] if arm == "matched" else "white")
                ticks.append((y, f"{label[spec]},\n{name}"))
                y += 1
        ax.set_yticks(*zip(*ticks))
        ax.set_ylim(y - 0.5, -0.5)
        ax.set_title(title, loc="left", fontsize=8)
    axes[0].axvline(0.5, color=MUTED, linewidth=1, linestyle=(0, (3, 2)))
    axes[0].set(xlim=(0.44, 0.74), xlabel="Dashed line: any rule that ignores the image")
    return fig, axes, specs


def finish_shuffled():
    fig, axes, specs = shuffled_control()
    # The always-present rule on the same images, from the label counts of each subset.
    for i, spec in enumerate(specs):
        value = DATA["shuffled_control"][spec]["always_present_macro_f1"]
        axes[1].plot([value] * 2, [2 * i - 0.45, 2 * i + 1.45], color=MUTED, linewidth=1, linestyle=(0, (3, 2)))
    axes[1].set(xlim=(0.2, 0.74), xlabel="Dashed line: every finding reported in every image")
    handles = [Line2D([], [], color=MUTED, marker="o", lw=2, label="Matching radiograph"),
               Line2D([], [], color=MUTED, marker="o", markerfacecolor="white", lw=2, label="Radiograph of another case")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7.5)
    fig.subplots_adjust(left=0.19, right=0.99, top=0.91, bottom=0.25, wspace=0.08)
    save(fig, "fig3_shuffled_control")


if __name__ == "__main__":
    study_flow()
    balanced_accuracy()
    finish_shuffled()
    print("figures written to", OUT)
