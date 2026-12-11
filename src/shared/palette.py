"""Chart colours shared by all pages (validated for colour-vision deficiency on white)."""

# Categorical, fixed order. Series keep their colour when others are filtered out.
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
REFERENCE = "#9a9a9a"      # benchmarks and reference lines
INK = "#3c3c3c"
GRID = "#ececec"
DASHES = ["solid", "dot", "dash", "dashdot", "longdash", "longdashdot"]   # second identity channel


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"
