import pandas as pd
import numpy as np

class AIAssistant:
    def __init__(self, portfolio_results, risk_metrics, market_data):
        self.portfolio = portfolio_results
        self.risk = risk_metrics
        self.data = market_data

    def generate_insights(self):
        insights = []
        if not self.portfolio: return ["No portfolio generated yet."]

        best_asset = max(self.portfolio, key=self.portfolio.get)
        insights.append(f"💡 **Asset Allocation**: The optimizer heavily favors **{best_asset}** ({self.portfolio[best_asset]:.1%}).")

        if self.risk.get('sharpe_ratio', 0) > 2.0:
            insights.append("🛡️ **Risk Efficiency**: Excellent Sharpe Ratio (> 2.0).")
        elif self.risk.get('sharpe_ratio', 0) < 0.5:
             insights.append("⚠️ **Risk Efficiency**: Low Sharpe Ratio.")

        if self.risk.get('annual_volatility', 0) > 0.25:
             insights.append("📉 **Volatility Alert**: High volatility detected (> 25%).")

        return insights

    def answer_query(self, query):
        q = query.lower()

        if "risk" in q or "volatility" in q:
            val = self.risk.get('annual_volatility', 0)
            return f"The estimated annualized volatility is **{val:.2%}**."

        elif "return" in q:
            val = self.risk.get('annual_return', 0)
            return f"The expected annualized return is **{val:.2%}**."

        elif "sharpe" in q:
            val = self.risk.get('sharpe_ratio', 0)
            return f"The Sharpe Ratio is **{val:.2f}**."

        else:
            return "I can answer questions about Risk, Returns, or Sharpe Ratio."