"""
Chart styling shared by every page, so all charts look like one system.

Colours follow a validated categorical palette (colour-blind-safe order):
  credit score:  Poor = blue, Standard = orange, Good = aqua (same as the EDA notebook)
  single-series charts: blue
Charts are Plotly, so every chart has hover tooltips, zoom and a download button.
"""
import plotly.graph_objects as go
import plotly.io as pio

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

SCORE_ORDER = ["Poor", "Standard", "Good"]
SCORE_COLORS = {"Poor": BLUE, "Standard": ORANGE, "Good": AQUA}

SEGMENT_ORDER = ["Stretched Borrowers", "Everyday Earners", "Affluent Achievers", "Loan-Free Savers"]
SEGMENT_COLORS = dict(zip(SEGMENT_ORDER, [BLUE, ORANGE, AQUA, YELLOW]))
SEGMENT_SYMBOLS = dict(zip(SEGMENT_ORDER, ["circle", "square", "diamond", "triangle-up"]))  # 2nd cue besides colour

ACTION_ORDER = ["Eligible for limit increase", "Keep current limit", "No increase, monitor", "Not eligible (under 18)",
                "Not scored: data needs fixing"]
ACTION_COLORS = dict(zip(ACTION_ORDER, [AQUA, BLUE, ORANGE, "#999999", "#c9ced6"]))

pio.templates["bank"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=TEXT),
    paper_bgcolor="white", plot_bgcolor="white",
    colorway=[BLUE, ORANGE, AQUA, YELLOW],
    xaxis=dict(gridcolor=GRID, linecolor="#999999", zeroline=False, title_font=dict(color=TEXT_2)),
    yaxis=dict(gridcolor=GRID, linecolor="#999999", zeroline=False, title_font=dict(color=TEXT_2)),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
    margin=dict(l=10, r=10, t=50, b=10),
    hoverlabel=dict(bgcolor="white", font_color=TEXT),
    bargap=0.25,
    title=dict(x=0, xanchor="left", font=dict(size=15)),
))
pio.templates.default = "bank"


def style_bars(fig):
    """Thin white gaps between bars/segments, and bar labels that stay readable on small screens:
    always horizontal (never rotated to fit a narrow bar); outside the bar for simple bar charts,
    centred inside the segments for stacked ones."""
    fig.update_traces(marker_line_color="white", marker_line_width=2, textangle=0, selector=dict(type="bar"))
    bars = [t for t in fig.data if t.type == "bar"]
    stacked = (fig.layout.barmode in ("stack", "relative", None) and len(bars) > 1
               and any(len(t.x if t.orientation != "h" else t.y) > 1 for t in bars))
    if stacked:
        fig.update_traces(textposition="inside", insidetextanchor="middle", selector=dict(type="bar"))
    else:
        fig.update_traces(textposition="outside", cliponaxis=False, selector=dict(type="bar"))
        # leave 15% headroom so the outside labels never run off the chart
        horizontal = any(t.orientation == "h" for t in bars)
        values = [v for t in bars for v in (t.x if horizontal else t.y) if isinstance(v, (int, float))]
        if values and min(values) >= 0 and any(t.text is not None or t.texttemplate for t in bars):
            (fig.update_xaxes if horizontal else fig.update_yaxes)(range=[0, max(values) * 1.15])
    fig.update_layout(uniformtext=dict(minsize=10, mode="hide"))   # hide a label rather than shrink it
    return fig
