"""
Responsive / media-query CSS rules.
"""


def responsive_styles(t) -> str:
    """반응형 레이아웃 CSS 반환."""
    return """
/* ═══ Responsive ═══════════════════════════════════════════════ */
@media (max-width: 900px) {
    [data-testid="column"] {
        width: 100% !important;
        flex: 1 1 100% !important;
        min-width: 100% !important;
    }
}
"""
