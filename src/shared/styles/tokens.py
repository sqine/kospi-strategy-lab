"""
Design tokens — 앱 전체 시각 변수의 단일 진실 공급원(Single Source of Truth).
색상·폰트·간격·테두리·그림자 등을 여기서만 수정하면 앱 전체에 반영.
"""


class _Namespace(dict):
    """dot-access를 지원하는 dict (tokens.color.primary 형태로 접근)."""
    def __getattr__(self, key):
        try:
            val = self[key]
            return _Namespace(val) if isinstance(val, dict) else val
        except KeyError:
            raise AttributeError(key)


tokens = _Namespace({

    # ── 색상 ──────────────────────────────────────────────────────
    "color": {
        # 브랜드 / 강조
        "primary":       "#0077B6",
        "primary_light": "#E8F4FD",
        "primary_mid":   "#B8DFF0",
        "primary_hover": "#D0EAFB",
        "primary_text":  "#1A6B9C",

        "danger":        "#D00000",
        "danger_light":  "#FDE8E8",
        "danger_btn_bg":    "rgba(208, 0, 0, 0.06)",
        "danger_btn_hover": "rgba(208, 0, 0, 0.14)",
        "danger_border":    "rgba(208, 0, 0, 0.35)",
        "danger_border_hover": "#D00000",

        # Tips / 추천
        "tips_bg":       "#FFFDF5",
        "tips_border":   "#F0E6C8",
        "tips_text":     "#A08050",
        "tips_btn_bg":   "#FDFAF2",
        "tips_btn_hover":"#F5EFE0",

        # 중립 (배경 · 테두리 · 텍스트)
        "bg_main":       "#FFFFFF",
        "bg_sidebar":    "#F8F9FA",
        "bg_card":       "#F8F9FA",
        "border":        "#E9ECEF",
        "border_light":  "#F0F0F0",

        "text":          "#212529",
        "text_muted":    "#6C757D",
    },

    # ── 타이포그래피 ──────────────────────────────────────────────
    "font": {
        "family":    "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
        "size_sm":   "0.85rem",
        "size_base": "1rem",
        "size_lg":   "1.15rem",
        "weight":    "600",
    },

    # ── 간격 ──────────────────────────────────────────────────────
    "spacing": {
        "xs": "4px",
        "sm": "8px",
        "md": "15px",
        "lg": "24px",
        "xl": "32px",
    },

    # ── 테두리 / 모서리 ───────────────────────────────────────────
    "radius": {
        "sm":  "6px",
        "md":  "8px",
        "lg":  "12px",
        "xl":  "16px",
    },

    # ── 사이드바 ──────────────────────────────────────────────────
    "sidebar": {
        "width":     "380px",
    },

    # ── 트랜지션 ──────────────────────────────────────────────────
    "transition": {
        "default": "all 0.3s ease",
    },
})
