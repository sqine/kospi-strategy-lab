"""
데이터 해석 모듈.

각 페이지의 데이터를 규칙 기반으로 해석하여 사용자에게
자동으로 인사이트를 제공하는 함수 모음.

AI 호출 없이 즉시 결과를 반환 (지연 없음).
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Any


# ──────────────────────────────────────────────────────────────────
# 스크리너
# ──────────────────────────────────────────────────────────────────

def interpret_screener(
    *,
    satisfied_df: pd.DataFrame,
    unsatisfied_df: pd.DataFrame,
    active_filters: list[dict],
    total_count: int,
) -> str:
    """스크리너 데이터를 해석하여 마크다운 문자열 반환."""
    sat_count = len(satisfied_df)
    hit_rate = sat_count / total_count * 100 if total_count else 0

    parts: list[str] = []
    parts.append("### 📊 스크리닝 결과 해석\n")
    parts.append(
        f"**{len(active_filters)}개 필터** 적용 → "
        f"**{sat_count}개 종목** 통과 "
        f"(전체 {total_count}개 중 **{hit_rate:.1f}%**)\n"
    )

    # 필터 요약
    if active_filters:
        fl = " · ".join(f"`{f['label']}` {f['min']:.1f} – {f['max']:.1f}" for f in active_filters)
        parts.append(f"**적용 필터:** {fl}\n")

    if satisfied_df.empty:
        parts.append("> ⚠️ 조건을 만족하는 종목이 없습니다. 필터를 완화해 보세요.\n")
        return "\n".join(parts)

    # RSI 분석
    if "RSI_14" in satisfied_df.columns:
        rsi = satisfied_df["RSI_14"].dropna()
        if not rsi.empty:
            rsi_mean = rsi.mean()
            oversold = int((rsi < 30).sum())
            overbought = int((rsi > 70).sum())

            if rsi_mean < 40:
                sig = "🔵 과매도 우세 — 반등 매수 기회 탐색 구간"
            elif rsi_mean > 60:
                sig = "🔴 과매수 우세 — 차익 실현 검토 구간"
            else:
                sig = "⚪ 중립 구간"

            parts.append(f"**📈 RSI 분석:** 평균 **{rsi_mean:.1f}** — {sig}")
            parts.append(f"  - 과매도(<30): **{oversold}**개 | 과매수(>70): **{overbought}**개\n")

    # 등락률 분석
    if "Pct_Change_1D" in satisfied_df.columns:
        pct = satisfied_df["Pct_Change_1D"].dropna()
        if not pct.empty:
            up = int((pct > 0).sum())
            down = int((pct < 0).sum())
            avg_chg = pct.mean()

            if up > down * 1.5:
                mood = "📈 **강세** 분위기"
            elif down > up * 1.5:
                mood = "📉 **약세** 분위기"
            else:
                mood = "➡️ **혼조세**"

            parts.append(f"**📉 당일 시장:** {mood} (평균 {avg_chg:+.2f}%)")
            parts.append(f"  - 상승 {up}개 | 하락 {down}개\n")

    # 5일 모멘텀
    if "Pct_Change_5D" in satisfied_df.columns:
        pct5 = satisfied_df["Pct_Change_5D"].dropna()
        if not pct5.empty:
            avg5 = pct5.mean()
            strong_up = int((pct5 > 5).sum())
            strong_down = int((pct5 < -5).sum())
            if strong_up or strong_down:
                parts.append(
                    f"**🔥 5일 모멘텀:** 평균 {avg5:+.2f}% | "
                    f"급등(>5%) {strong_up}개 · 급락(<-5%) {strong_down}개\n"
                )

    parts.append("---\n💬 필터 변경을 지시하거나 분석을 요청해 보세요!")
    return "\n".join(parts)


# ──────────────────────────────────────────────────────────────────
# 주가 분석
# ──────────────────────────────────────────────────────────────────

def interpret_analysis(
    *,
    stock_name: str,
    ticker: str,
    start_date: Any,
    end_date: Any,
    period_return: float,
    last_close: float,
    first_close: float,
    data_points: int,
    active_indicators: list[str],
    inv_summary: str,
    df_plot: pd.DataFrame | None = None,
) -> str:
    """주가 분석 데이터를 해석하여 마크다운 문자열 반환."""
    parts: list[str] = []
    parts.append(f"### 📊 {stock_name} ({ticker}) 분석 해석\n")
    parts.append(f"**분석 기간:** {start_date} ~ {end_date} ({data_points}거래일)\n")

    # 수익률 해석
    if period_return > 10:
        ret_label = "🟢 **강한 상승세**"
    elif period_return > 0:
        ret_label = "🟢 **상승**"
    elif period_return > -10:
        ret_label = "🔴 **하락**"
    else:
        ret_label = "🔴 **강한 하락세**"

    parts.append(
        f"**수익률:** {period_return:+.2f}% {ret_label} | "
        f"현재가 **{last_close:,.0f}원**\n"
    )

    # 변동성 분석
    if df_plot is not None and not df_plot.empty and "Close" in df_plot.columns:
        closes = df_plot["Close"].dropna()
        if len(closes) > 5:
            daily_returns = closes.pct_change().dropna()
            vol = daily_returns.std() * (252 ** 0.5) * 100  # 연환산 변동성
            if vol > 40:
                vol_label = "🔴 **고변동성** — 리스크 관리 필수"
            elif vol > 25:
                vol_label = "🟡 **보통**"
            else:
                vol_label = "🟢 **저변동성** — 안정적"
            parts.append(f"**변동성:** 연환산 {vol:.1f}% {vol_label}\n")

            # 최근 추세 (20일 vs 60일 이평)
            if len(closes) >= 60:
                ma20 = closes.rolling(20).mean().iloc[-1]
                ma60 = closes.rolling(60).mean().iloc[-1]
                price = closes.iloc[-1]

                if price > ma20 > ma60:
                    trend = "📈 **상승 추세** (가격 > MA20 > MA60)"
                elif price < ma20 < ma60:
                    trend = "📉 **하락 추세** (가격 < MA20 < MA60)"
                elif ma20 > ma60:
                    trend = "↗️ **단기 조정** 중이나 중기 상승 기조 유지"
                else:
                    trend = "↘️ **반등** 시도 중이나 중기 하락 기조"
                parts.append(f"**추세 진단:** {trend}\n")
            elif len(closes) >= 20:
                ma20 = closes.rolling(20).mean().iloc[-1]
                price = closes.iloc[-1]
                if price > ma20:
                    parts.append("**추세:** 📈 20일 이평선 위 — 단기 상승 흐름\n")
                else:
                    parts.append("**추세:** 📉 20일 이평선 아래 — 단기 하락 흐름\n")

    # 활성 지표
    if active_indicators:
        parts.append(f"**활성 지표:** {', '.join(active_indicators[:6])}\n")

    # 수급
    if inv_summary and inv_summary != "수급 데이터 없음":
        parts.append(f"**수급 요약:** {inv_summary}\n")

    parts.append("---\n💬 추세, 지지/저항, 매매 시그널 등 더 궁금한 점을 물어보세요!")
    return "\n".join(parts)


# ──────────────────────────────────────────────────────────────────
# 종목 비교
# ──────────────────────────────────────────────────────────────────

def interpret_comparison(
    *,
    selected_items: list[str],
    returns_summary: dict[str, str],
    base_item: str,
    compare_with: str,
    best_lag: int,
    max_corr: float,
    metric_type: str,
    start_date: Any,
    end_date: Any,
) -> str:
    """종목 비교 데이터를 해석하여 마크다운 문자열 반환."""
    parts: list[str] = []
    parts.append(f"### 📊 {len(selected_items)}개 항목 비교 분석 해석\n")
    parts.append(f"**분석 기간:** {start_date} ~ {end_date}\n")

    # 수익률 순위
    parsed = {}
    for k, v in returns_summary.items():
        try:
            parsed[k] = float(v.replace("%", "").replace("+", ""))
        except (ValueError, AttributeError):
            pass

    if parsed:
        ranked = sorted(parsed.items(), key=lambda x: x[1], reverse=True)
        parts.append("**📈 수익률 순위:**")
        for i, (name, ret) in enumerate(ranked):
            medal = ["🥇", "🥈", "🥉"][i] if i < 3 else f"{i+1}."
            color = "🟢" if ret > 0 else "🔴"
            parts.append(f"  {medal} {name}: {color} **{ret:+.2f}%**")
        parts.append("")

    # 상관관계 해석
    abs_corr = abs(max_corr)
    if abs_corr > 0.7:
        strength = "**매우 강한** 상관관계"
    elif abs_corr > 0.4:
        strength = "**중간** 수준 상관관계"
    else:
        strength = "**약한** 상관관계"

    direction = "양의" if max_corr > 0 else "음의"

    parts.append(f"**🔗 상관관계 분석:** {compare_with} → {base_item}")
    parts.append(f"  - {direction} {strength} (r = **{max_corr:.3f}**)")

    if best_lag == 0:
        lag_interp = "두 종목은 **동시에** 움직이는 경향"
    elif best_lag <= 3:
        lag_interp = f"{compare_with}가 **{best_lag}일 선행** — 단기 예측 지표로 활용 가능"
    else:
        lag_interp = f"{compare_with}가 **{best_lag}일 선행** — 중기적 연관성 존재"

    parts.append(f"  - 최적 Lag: **{best_lag}일** — {lag_interp}\n")

    # 투자 인사이트
    if parsed:
        spread = max(parsed.values()) - min(parsed.values())
        if spread > 20:
            parts.append("**💡 인사이트:** 종목 간 성과 괴리가 크므로 페어 트레이딩 기회를 검토해 보세요.\n")
        elif spread < 5:
            parts.append("**💡 인사이트:** 종목 간 성과가 유사하여 분산 효과가 제한적일 수 있습니다.\n")

    parts.append("---\n💬 선행/후행 관계, 페어 트레이딩, 포트폴리오 구성 등을 물어보세요!")
    return "\n".join(parts)


# ──────────────────────────────────────────────────────────────────
# 전략 수립 (백테스트)
# ──────────────────────────────────────────────────────────────────

def interpret_strategy(
    *,
    ticker_name: str,
    metrics: dict,
    run_params: dict,
) -> str:
    """백테스트 결과를 해석하여 마크다운 문자열 반환."""
    parts: list[str] = []
    parts.append(f"### 📊 {ticker_name} 백테스트 결과 해석\n")

    total_ret = metrics.get("total_return", 0)
    sharpe = metrics.get("sharpe", 0)
    mdd = metrics.get("max_drawdown", 0)
    win_rate = metrics.get("win_rate", 0)
    cagr = metrics.get("cagr", 0)
    buy_count = metrics.get("buy_count", 0)

    # 종합 등급
    score = 0
    if total_ret > 10:
        score += 2
    elif total_ret > 0:
        score += 1
    if sharpe > 1.0:
        score += 2
    elif sharpe > 0.5:
        score += 1
    if abs(mdd) < 15:
        score += 2
    elif abs(mdd) < 25:
        score += 1
    if win_rate > 55:
        score += 1

    exposure_pct = metrics.get("exposure_pct")
    if exposure_pct is not None and exposure_pct < 20 and score >= 4:
        # 거의 현금으로만 있던 결과는 샤프·MDD가 좋아 보여도 근거가 약하다
        grade = "🟡 **보통** — 지표는 양호하지만 평균 투자 비중이 낮아 판단 근거가 약함"
    elif score >= 6:
        grade = "🟢 **우수** — 수익성과 안정성이 모두 양호"
    elif score >= 4:
        grade = "🟡 **보통** — 일부 지표에서 개선 여지 있음"
    elif score >= 2:
        grade = "🟠 **주의** — 리스크 대비 수익이 부족"
    else:
        grade = "🔴 **위험** — 전략 재검토 필요"

    parts.append(f"**종합 평가:** {grade}\n")

    # 핵심 지표
    parts.append("| 지표 | 값 | 평가 |")
    parts.append("|------|-----|------|")

    ret_eval = "✅ 양호" if total_ret > 0 else "❌ 손실"
    parts.append(f"| 총수익률 | **{total_ret:.2f}%** | {ret_eval} |")

    cagr_eval = "✅" if cagr > 5 else ("⚠️" if cagr > 0 else "❌")
    parts.append(f"| CAGR | **{cagr:.2f}%** | {cagr_eval} |")

    sharpe_eval = "✅ 우수" if sharpe > 1 else ("⚠️ 보통" if sharpe > 0.5 else "❌ 부족")
    parts.append(f"| 샤프 비율 | **{sharpe:.2f}** | {sharpe_eval} |")

    mdd_eval = "✅ 안정" if abs(mdd) < 15 else ("⚠️ 보통" if abs(mdd) < 30 else "❌ 위험")
    parts.append(f"| MDD | **{mdd:.2f}%** | {mdd_eval} |")

    wr_eval = "✅" if win_rate > 50 else "❌"
    parts.append(f"| 승률 | **{win_rate:.1f}%** | {wr_eval} |")
    parts.append("")

    # 거래 빈도
    if buy_count == 0:
        parts.append("⚠️ **매수 시그널이 발생하지 않았습니다.** 조건을 완화해 보세요.\n")
    elif buy_count < 5:
        parts.append(f"ℹ️ 매수 횟수 {buy_count}회 — 표본이 적어 통계적 신뢰도가 낮을 수 있습니다.\n")

    # 투자 비중 · 비용
    exposure = metrics.get("exposure_pct")
    if exposure is not None and exposure < 20:
        parts.append(f"ℹ️ 평균 투자 비중 {exposure:.1f}% — 자금 대부분이 현금으로 남아 있어 "
                     "수익률이 신호 품질보다 포지션 크기에 좌우됩니다.\n")
    fees, taxes = metrics.get("total_fees", 0), metrics.get("total_taxes", 0)
    if fees or taxes:
        parts.append(f"💸 거래 비용: 수수료 {fees:,.0f}원 · 매도세 {taxes:,.0f}원 (수익률에 반영됨)\n")

    # 리스크 분석
    if abs(mdd) > 30:
        parts.append("⚠️ **MDD 30% 초과** — 손절(Stop-Loss) 규칙 추가를 권장합니다.\n")

    if sharpe < 0:
        parts.append("⚠️ **음의 샤프 비율** — 무위험 수익률 대비 성과가 부족합니다.\n")

    parts.append("---\n💬 수익 원인, MDD 구간, 최적화 방안 등을 물어보세요!")
    return "\n".join(parts)


# ──────────────────────────────────────────────────────────────────
# 전략 비교
# ──────────────────────────────────────────────────────────────────

def interpret_strategy_comparison(
    *,
    success_df: pd.DataFrame,
    n_strats: int,
    n_stocks: int,
    n_scenarios: int,
) -> str:
    """전략 비교 결과를 해석하여 마크다운 문자열 반환."""
    parts: list[str] = []
    parts.append(
        f"### 📊 전략 비교 분석 해석\n"
        f"**{n_strats}개 전략 × {n_stocks}개 종목 × {n_scenarios}개 시나리오** "
        f"= **{len(success_df)}개 조합** 분석 완료\n"
    )

    if success_df.empty:
        parts.append("> ⚠️ 성공한 백테스트 결과가 없습니다.\n")
        return "\n".join(parts)

    avg_ret = success_df["총 수익률(%)"].mean()
    avg_sharpe = success_df["샤프"].mean()
    avg_mdd = success_df["MDD(%)"].mean()

    best = success_df.loc[success_df["총 수익률(%)"].idxmax()]
    worst = success_df.loc[success_df["총 수익률(%)"].idxmin()]

    # 종합 현황
    profit_count = int((success_df["총 수익률(%)"] > 0).sum())
    loss_count = len(success_df) - profit_count
    profit_ratio = profit_count / len(success_df) * 100

    parts.append(
        f"**수익 조합:** {profit_count}개 ({profit_ratio:.0f}%) | "
        f"**손실 조합:** {loss_count}개\n"
    )
    parts.append(f"**평균 수익률:** {avg_ret:+.2f}% | **평균 샤프:** {avg_sharpe:.2f} | **평균 MDD:** {avg_mdd:.2f}%\n")

    # 최고/최저
    parts.append(
        f"🏆 **최고:** `{best['전략']}` × `{best['종목']}` × `{best['시나리오']}` "
        f"→ **{best['총 수익률(%)']:.2f}%**"
    )
    parts.append(
        f"⚠️ **최저:** `{worst['전략']}` × `{worst['종목']}` × `{worst['시나리오']}` "
        f"→ **{worst['총 수익률(%)']:.2f}%**\n"
    )

    # 전략별 안정성 (수익률 표준편차)
    if n_strats > 1:
        strat_stats = success_df.groupby("전략")["총 수익률(%)"].agg(["mean", "std"])
        most_stable = strat_stats["std"].idxmin()
        parts.append(
            f"**📊 가장 안정적인 전략:** `{most_stable}` "
            f"(수익률 표준편차 {strat_stats.loc[most_stable, 'std']:.2f}%)\n"
        )

    parts.append("---\n💬 최적 조합, 강건성 평가, 포트폴리오 구성 등을 물어보세요!")
    return "\n".join(parts)


# ──────────────────────────────────────────────────────────────────
# 매크로
# ──────────────────────────────────────────────────────────────────

def interpret_macro(
    *,
    selected_label: str,
    recent_val: float,
    m_change: float,
    trend_desc: str,
    target_sector: str,
    corr_val: float,
    period_desc: str,
    corr_matrix: pd.DataFrame | None = None,
) -> str:
    """매크로 데이터를 해석하여 마크다운 문자열 반환."""
    parts: list[str] = []
    parts.append(f"### 📊 매크로 분석 해석: {selected_label}\n")

    # 추세 해석
    if abs(m_change) < 0.5:
        trend_signal = "➡️ **보합** — 뚜렷한 방향성 없음"
    elif m_change > 3:
        trend_signal = "🔴 **급등** — 급격한 변화에 주의"
    elif m_change > 0:
        trend_signal = "📈 **상승세**"
    elif m_change > -3:
        trend_signal = "📉 **하락세**"
    else:
        trend_signal = "🔴 **급락** — 급격한 변화에 주의"

    parts.append(
        f"**{period_desc} 변화율:** {m_change:+.2f}% {trend_signal}\n"
        f"**현재값:** {recent_val:,.2f}\n"
    )

    # 상관관계 해석
    abs_corr = abs(corr_val) if pd.notnull(corr_val) else 0
    if abs_corr > 0.7:
        corr_strength = "매우 강함"
    elif abs_corr > 0.4:
        corr_strength = "보통"
    elif abs_corr > 0.2:
        corr_strength = "약함"
    else:
        corr_strength = "무시할 수준"

    corr_dir = "양의" if corr_val > 0 else "음의"
    parts.append(
        f"**🔗 {target_sector}와의 상관관계:** {corr_dir} **{abs_corr:.3f}** ({corr_strength})\n"
    )

    # 환율 특화 해석
    if "USD/KRW" in selected_label:
        if m_change > 1:
            parts.append(
                "⚠️ **환율 급등 (원화 약세):** 외국인 이탈 가능성 증가, "
                "수출주 유리 / 수입주·내수주 불리\n"
            )
        elif m_change < -1:
            parts.append(
                "✅ **환율 하락 (원화 강세):** 외국인 수급 개선 기대, "
                "항공·여행주 우호적 환경\n"
            )

    # 금리 특화 해석
    if "금리" in selected_label or "Interest" in selected_label or "Yield" in selected_label:
        if m_change > 0.5:
            parts.append("⚠️ **금리 상승:** 성장주 밸류에이션 압박, 금융주 수혜 가능\n")
        elif m_change < -0.5:
            parts.append("✅ **금리 하락:** 유동성 개선 기대, 성장주에 우호적\n")

    # 상관관계 매트릭스 요약
    if corr_matrix is not None and selected_label in corr_matrix.index:
        row = corr_matrix.loc[selected_label].dropna()
        if not row.empty:
            top_pos = row.nlargest(2)
            top_neg = row.nsmallest(2)
            pos_str = ", ".join(f"`{k}`({v:+.3f})" for k, v in top_pos.items())
            neg_str = ", ".join(f"`{k}`({v:+.3f})" for k, v in top_neg.items())
            parts.append(f"**양의 상관 Top:** {pos_str}")
            parts.append(f"**음의 상관 Top:** {neg_str}\n")

    parts.append("---\n💬 시나리오 분석, 리스크 진단, 섹터 로테이션 등을 물어보세요!")
    return "\n".join(parts)
