"""
Build the Publication Method Figure for Feedback-Coupled Pre-Routing.

This script creates a clean conceptual publication figure contrasting:

    conventional scheduling/routing separation

with:

    physically feedback-coupled pre-routing scheduling.

The proposed pipeline explicitly exposes the physical mapping produced
by bounded routing and feeds that mapping back into the next logical
scheduling decision.

Generated artifacts:

    results/publication/feedback_coupled_prerouting_method.png
    results/publication/feedback_coupled_prerouting_method.pdf

No compiler or routing experiment is executed.

Author:
    Rakesh Das

Affiliation:
    Indian Institute of Engineering Science and Technology (IIEST), Shibpur
"""

from pathlib import Path

import matplotlib.pyplot as plt

from matplotlib.patches import (
    FancyArrowPatch,
    FancyBboxPatch,
)


# ============================================================
# Paths
# ============================================================

PUBLICATION_DIRECTORY = (
    Path("results")
    / "publication"
)

OUTPUT_PNG_PATH = (
    PUBLICATION_DIRECTORY
    / "feedback_coupled_prerouting_method.png"
)

OUTPUT_PDF_PATH = (
    PUBLICATION_DIRECTORY
    / "feedback_coupled_prerouting_method.pdf"
)


# ============================================================
# Figure configuration
# ============================================================

FIGURE_WIDTH = 7.15
FIGURE_HEIGHT = 4.15

PNG_DPI = 400

TEXT_SIZE = 7.8
SECTION_SIZE = 8.8
PANEL_SIZE = 9.0
NOTE_SIZE = 7.1
FEEDBACK_TEXT_SIZE = 7.1

BOX_LINE_WIDTH = 1.0

PROCESS_ARROW_LINE_WIDTH = 1.10
PROCESS_ARROW_MUTATION_SCALE = 9

FEEDBACK_LINE_WIDTH = 1.15
FEEDBACK_COLOR = "black"


# ============================================================
# Drawing helpers
# ============================================================

def draw_box(
    axis,
    center_x,
    center_y,
    width,
    height,
    text,
    fontsize=TEXT_SIZE,
):
    """
    Draw one centered rounded process box.
    """

    left = (
        center_x
        - width
        / 2.0
    )

    bottom = (
        center_y
        - height
        / 2.0
    )

    patch = FancyBboxPatch(
        (
            left,
            bottom,
        ),
        width,
        height,
        boxstyle=(
            "round,pad=0.010,"
            "rounding_size=0.016"
        ),
        linewidth=BOX_LINE_WIDTH,
        fill=False,
    )

    axis.add_patch(
        patch
    )

    axis.text(
        center_x,
        center_y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        linespacing=1.15,
    )

    return {
        "left": left,
        "right": left
        + width,

        "bottom": bottom,
        "top": bottom
        + height,

        "center_x": center_x,
        "center_y": center_y,
    }


def draw_vertical_arrow(
    axis,
    upper_box,
    lower_box,
):
    """
    Draw one straight downward arrow between two adjacent process boxes.

    The arrow begins exactly at the lower edge of the upper box and
    terminates exactly at the upper edge of the lower box.
    """

    start = (
        upper_box[
            "center_x"
        ],
        upper_box[
            "bottom"
        ],
    )

    end = (
        lower_box[
            "center_x"
        ],
        lower_box[
            "top"
        ],
    )

    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=(
            PROCESS_ARROW_MUTATION_SCALE
        ),
        linewidth=(
            PROCESS_ARROW_LINE_WIDTH
        ),
        shrinkA=0.0,
        shrinkB=0.0,
    )

    axis.add_patch(
        arrow
    )


# ============================================================
# Panel (a): conventional compilation
# ============================================================

def draw_conventional_panel(
    axis,
):
    """
    Draw conventional separated scheduling and routing.

    Box spacing is chosen so process arrows have approximately the same
    visible length as those in the proposed pipeline.
    """

    axis.text(
        0.02,
        0.975,
        "(a)",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=PANEL_SIZE,
        fontweight="bold",
    )

    axis.text(
        0.50,
        0.93,
        "Conventional compilation",
        ha="center",
        va="center",
        fontsize=SECTION_SIZE,
        fontweight="bold",
    )

    # --------------------------------------------------------
    # Wider boxes plus a wrapped routing label prevent text
    # from extending outside the middle box.
    #
    # Center separation = 0.20
    # Box height        = 0.13
    # Visible arrow gap = 0.07
    # --------------------------------------------------------

    box_width = 0.70
    box_height = 0.13

    logical = draw_box(
        axis,
        center_x=0.50,
        center_y=0.70,
        width=box_width,
        height=box_height,
        text="Logical scheduling",
    )

    routing = draw_box(
        axis,
        center_x=0.50,
        center_y=0.50,
        width=box_width,
        height=box_height,
        text=(
            "Full-circuit routing\n"
            "/ mapping"
        ),
    )

    physical = draw_box(
        axis,
        center_x=0.50,
        center_y=0.30,
        width=box_width,
        height=box_height,
        text="Physical executable circuit",
    )

    draw_vertical_arrow(
        axis,
        logical,
        routing,
    )

    draw_vertical_arrow(
        axis,
        routing,
        physical,
    )

    axis.text(
        0.50,
        0.105,
        "Scheduling is fixed before physical routing.",
        ha="center",
        va="center",
        fontsize=NOTE_SIZE,
    )


# ============================================================
# Panel (b): proposed feedback-coupled scheduling
# ============================================================

def draw_proposed_panel(
    axis,
):
    """
    Draw physically feedback-coupled pre-routing.

    Box dimensions and vertical spacing are selected so process arrows
    are clearly visible and comparable in length to those in panel (a).
    """

    axis.text(
        0.02,
        0.975,
        "(b)",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=PANEL_SIZE,
        fontweight="bold",
    )

    axis.text(
        0.46,
        0.93,
        "Physically feedback-coupled pre-routing",
        ha="center",
        va="center",
        fontsize=SECTION_SIZE,
        fontweight="bold",
    )

    center_x = 0.43

    # --------------------------------------------------------
    # Previous version:
    #   center separation ~0.135
    #   box height        ~0.090
    #   arrow gap         ~0.045
    #
    # Revised version:
    #   center separation = 0.145
    #   box height        = 0.075
    #   arrow gap         = 0.070
    #
    # This makes the stage transitions visually clear.
    # --------------------------------------------------------

    box_width = 0.58
    box_height = 0.075

    y_positions = (
        0.825,
        0.680,
        0.535,
        0.390,
        0.245,
        0.100,
    )

    labels = (
        "Dependency-ready logical frontier",
        "Backend-aware candidate scoring",
        "Bounded interaction-block selection",
        "Physically route selected block",
        "Extract resulting physical mapping",
        "Propagate mapping to compiler state",
    )

    boxes = []

    for y_position, label in zip(
        y_positions,
        labels,
    ):

        box = draw_box(
            axis,
            center_x=center_x,
            center_y=y_position,
            width=box_width,
            height=box_height,
            text=label,
        )

        boxes.append(
            box
        )

    for upper_box, lower_box in zip(
        boxes[
            :-1
        ],
        boxes[
            1:
        ],
    ):

        draw_vertical_arrow(
            axis,
            upper_box,
            lower_box,
        )

    # ========================================================
    # Continuous external physical-layout feedback loop
    # ========================================================

    feedback_x = 0.86

    bottom_box = boxes[
        -1
    ]

    top_box = boxes[
        0
    ]

    start_y = bottom_box[
        "center_y"
    ]

    end_y = top_box[
        "center_y"
    ]

    # --------------------------------------------------------
    # Lower horizontal segment.
    # --------------------------------------------------------

    axis.plot(
        [
            bottom_box[
                "right"
            ],
            feedback_x,
        ],
        [
            start_y,
            start_y,
        ],
        linewidth=FEEDBACK_LINE_WIDTH,
        color=FEEDBACK_COLOR,
        solid_capstyle="butt",
    )

    # --------------------------------------------------------
    # Vertical return segment.
    # --------------------------------------------------------

    axis.plot(
        [
            feedback_x,
            feedback_x,
        ],
        [
            start_y,
            end_y,
        ],
        linewidth=FEEDBACK_LINE_WIDTH,
        color=FEEDBACK_COLOR,
        solid_capstyle="butt",
    )

    # --------------------------------------------------------
    # Arrow entering the next dependency-ready frontier.
    # --------------------------------------------------------

    feedback_arrow = FancyArrowPatch(
        (
            feedback_x,
            end_y,
        ),
        (
            top_box[
                "right"
            ],
            end_y,
        ),
        arrowstyle="-|>",
        mutation_scale=(
            PROCESS_ARROW_MUTATION_SCALE
        ),
        linewidth=FEEDBACK_LINE_WIDTH,
        color=FEEDBACK_COLOR,
        shrinkA=0.0,
        shrinkB=0.0,
    )

    axis.add_patch(
        feedback_arrow
    )

    # --------------------------------------------------------
    # Feedback annotation.
    # --------------------------------------------------------

    axis.text(
        feedback_x
        + 0.055,
        (
            start_y
            + end_y
        )
        / 2.0,
        "physical-layout\nfeedback",
        ha="center",
        va="center",
        fontsize=FEEDBACK_TEXT_SIZE,
        rotation=90,
        linespacing=1.10,
    )


# ============================================================
# Figure construction
# ============================================================

def build_figure():
    """
    Build the final clean publication method figure.
    """

    PUBLICATION_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(
            FIGURE_WIDTH,
            FIGURE_HEIGHT,
        ),
        gridspec_kw={
            "width_ratios": [
                0.82,
                1.38,
            ],
        },
    )

    for axis in axes:

        axis.set_xlim(
            0.0,
            1.0,
        )

        axis.set_ylim(
            0.0,
            1.0,
        )

        axis.axis(
            "off"
        )

    draw_conventional_panel(
        axes[
            0
        ]
    )

    draw_proposed_panel(
        axes[
            1
        ]
    )

    # --------------------------------------------------------
    # Panel divider.
    # --------------------------------------------------------

    axes[
        0
    ].plot(
        [
            1.035,
            1.035,
        ],
        [
            0.08,
            0.93,
        ],
        transform=axes[
            0
        ].transAxes,
        linewidth=0.7,
        alpha=0.5,
        clip_on=False,
    )

    figure.subplots_adjust(
        left=0.025,
        right=0.985,
        bottom=0.035,
        top=0.985,
        wspace=0.16,
    )

    figure.savefig(
        OUTPUT_PNG_PATH,
        dpi=PNG_DPI,
        bbox_inches="tight",
    )

    figure.savefig(
        OUTPUT_PDF_PATH,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


# ============================================================
# Verification
# ============================================================

def verify_output(
    path,
):
    """
    Verify one generated publication artifact.
    """

    if not path.exists():

        raise RuntimeError(
            "Expected publication figure missing: "
            f"{path}"
        )

    if path.stat().st_size <= 0:

        raise RuntimeError(
            "Generated publication figure is empty: "
            f"{path}"
        )


# ============================================================
# Main
# ============================================================

def main():
    """
    Build final publication method figure.
    """

    build_figure()

    verify_output(
        OUTPUT_PNG_PATH
    )

    verify_output(
        OUTPUT_PDF_PATH
    )

    print()
    print("=" * 118)

    print(
        "Publication Method Figure"
    )

    print("=" * 118)

    print()

    print(
        "Panel (a): conventional separated flow"
    )

    print(
        "Panel (b): feedback-coupled pre-routing flow"
    )

    print()

    print(
        "Conventional routing label : wrapped inside box"
    )

    print(
        "Conventional arrow gap     : approximately 0.070"
    )

    print(
        "Proposed arrow gap         : approximately 0.070"
    )

    print(
        "Feedback path              : continuous external loop"
    )

    print()

    print(
        "PNG : "
        f"{OUTPUT_PNG_PATH}"
    )

    print(
        "PDF : "
        f"{OUTPUT_PDF_PATH}"
    )

    print()

    print(
        "No compiler or routing experiment was executed."
    )


if __name__ == "__main__":
    main()