# Enhanced Monte Carlo Trading Analysis
# Comprehensive portfolio risk and return analysis using Monte Carlo simulation

import marimo

__generated_with = "0.15.2"
app = marimo.App(width="full")


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    import warnings

    warnings.filterwarnings("ignore")

    # Set style for better visualizations
    plt.style.use("seaborn-v0_8")
    sns.set_palette("husl")
    return np, plt


@app.cell
def _():
    # Trading Strategy Parameters
    account_balance = 30000  # Starting account balance ($)
    win_rate = 0.40  # Probability of winning a trade (40%)
    reward_risk = 2  # Reward:Risk ratio (2:1)
    risk_pct = 0.01  # Risk % per trade (1%)
    trade_count = 350  # Number of trades to simulate
    num_simulations = (
        10000  # Number of Monte Carlo runs (increased for better accuracy)
    )

    # Additional parameters for enhanced analysis
    confidence_levels = [0.05, 0.25, 0.5, 0.75, 0.95]  # Percentiles for analysis
    risk_free_rate = 0.02  # Annual risk-free rate (2%)

    # Display strategy parameters
    print(
        f"""
    # Enhanced Monte Carlo Trading Analysis

    ## Strategy Parameters
    - **Starting Balance**: ${account_balance:,}
    - **Win Rate**: {win_rate:.1%}
    - **Reward:Risk Ratio**: {reward_risk}:1
    - **Risk per Trade**: {risk_pct:.1%}
    - **Number of Trades**: {trade_count:,}
    - **Simulations**: {num_simulations:,}
    """
    )
    return (
        account_balance,
        confidence_levels,
        num_simulations,
        reward_risk,
        risk_free_rate,
        risk_pct,
        trade_count,
        win_rate,
    )


@app.cell
def _(
    account_balance,
    np,
    num_simulations,
    reward_risk,
    risk_pct,
    trade_count,
    win_rate,
):
    # Enhanced Monte Carlo simulation with additional metrics
    results = []
    trade_returns = []
    max_drawdowns = []
    consecutive_losses = []

    print(f"Running {num_simulations:,} Monte Carlo simulations...")

    for sim in range(num_simulations):
        balance = account_balance
        balances = [balance]
        returns = []
        peak = balance
        max_dd = 0
        current_loss_streak = 0
        max_loss_streak = 0

        for trade in range(trade_count):
            risk_amount = balance * risk_pct
            if np.random.rand() < win_rate:  # Win
                trade_return = risk_amount * reward_risk
                balance += trade_return
                current_loss_streak = 0  # Reset loss streak
            else:  # Loss
                trade_return = -risk_amount
                balance -= risk_amount
                current_loss_streak += 1
                max_loss_streak = max(max_loss_streak, current_loss_streak)

            returns.append(trade_return)
            balances.append(balance)

            # Track maximum drawdown
            if balance > peak:
                peak = balance
            drawdown = (peak - balance) / peak
            max_dd = max(max_dd, drawdown)

        results.append(balances)
        trade_returns.append(returns)
        max_drawdowns.append(max_dd)
        consecutive_losses.append(max_loss_streak)

        if (sim + 1) % 1000 == 0:
            print(f"Completed {sim + 1:,} simulations...")

    results = np.array(results)
    trade_returns = np.array(trade_returns)
    max_drawdowns = np.array(max_drawdowns)
    consecutive_losses = np.array(consecutive_losses)

    print("Simulation complete!")
    return consecutive_losses, max_drawdowns, results


@app.cell
def _(
    account_balance,
    confidence_levels,
    consecutive_losses,
    max_drawdowns,
    np,
    results,
    risk_free_rate,
):
    # Comprehensive statistical analysis
    profits = results[:, -1] - account_balance
    total_returns = profits / account_balance  # Renamed to avoid conflict

    # Calculate additional metrics
    mean_total_return = np.mean(total_returns)
    volatility = np.std(total_returns)
    sharpe_ratio = (
        (mean_total_return - risk_free_rate) / volatility if volatility > 0 else 0
    )

    # Value at Risk (VaR) and Conditional VaR (CVaR)
    var_95 = np.percentile(total_returns, 5)  # 5th percentile (95% VaR)
    var_99 = np.percentile(total_returns, 1)  # 1st percentile (99% VaR)
    cvar_95 = np.mean(total_returns[total_returns <= var_95])
    cvar_99 = np.mean(total_returns[total_returns <= var_99])

    # Percentile analysis
    percentiles = np.percentile(results[:, -1], [p * 100 for p in confidence_levels])

    # Risk metrics
    max_dd_mean = np.mean(max_drawdowns)
    max_dd_95 = np.percentile(max_drawdowns, 95)
    max_consecutive_losses = np.max(consecutive_losses)
    mean_consecutive_losses = np.mean(consecutive_losses)

    # Win/Loss analysis
    profitable_sims = np.sum(results[:, -1] > account_balance)
    probability_of_profit = profitable_sims / len(results[:, -1]) * 100

    # Create comprehensive analysis dictionary
    analysis = {
        "Basic Statistics": {
            "Mean Final Balance": f"${np.mean(results[:, -1]):,.2f}",
            "Median Final Balance": f"${np.median(results[:, -1]):,.2f}",
            "Best Case": f"${np.max(results[:, -1]):,.2f}",
            "Worst Case": f"${np.min(results[:, -1]):,.2f}",
            "Standard Deviation": f"${np.std(results[:, -1]):,.2f}",
        },
        "Return Metrics": {
            "Mean Total Return": f"{mean_total_return:.2%}",
            "Median Total Return": f"{np.median(total_returns):.2%}",
            "Volatility": f"{volatility:.2%}",
            "Sharpe Ratio": f"{sharpe_ratio:.3f}",
        },
        "Risk Metrics": {
            "Probability of Profit": f"{probability_of_profit:.1f}%",
            "95% VaR": f"{var_95:.2%}",
            "99% VaR": f"{var_99:.2%}",
            "95% CVaR": f"{cvar_95:.2%}",
            "99% CVaR": f"{cvar_99:.2%}",
            "Mean Max Drawdown": f"{max_dd_mean:.2%}",
            "95th Percentile Max Drawdown": f"{max_dd_95:.2%}",
        },
        "Loss Analysis": {
            "Max Consecutive Losses": f"{max_consecutive_losses}",
            "Mean Consecutive Losses": f"{mean_consecutive_losses:.1f}",
        },
    }

    # Display analysis
    print(
        f"""
    ## 📊 Comprehensive Analysis Results

    ### Basic Statistics
    - **Mean Final Balance**: {analysis['Basic Statistics']['Mean Final Balance']}
    - **Median Final Balance**: {analysis['Basic Statistics']['Median Final Balance']}
    - **Best Case**: {analysis['Basic Statistics']['Best Case']}
    - **Worst Case**: {analysis['Basic Statistics']['Worst Case']}
    - **Standard Deviation**: {analysis['Basic Statistics']['Standard Deviation']}

    ### Return Metrics
    - **Mean Total Return**: {analysis['Return Metrics']['Mean Total Return']}
    - **Median Total Return**: {analysis['Return Metrics']['Median Total Return']}
    - **Volatility**: {analysis['Return Metrics']['Volatility']}
    - **Sharpe Ratio**: {analysis['Return Metrics']['Sharpe Ratio']}

    ### Risk Metrics
    - **Probability of Profit**: {analysis['Risk Metrics']['Probability of Profit']}
    - **95% Value at Risk**: {analysis['Risk Metrics']['95% VaR']}
    - **99% Value at Risk**: {analysis['Risk Metrics']['99% VaR']}
    - **95% Conditional VaR**: {analysis['Risk Metrics']['95% CVaR']}
    - **99% Conditional VaR**: {analysis['Risk Metrics']['99% CVaR']}
    - **Mean Maximum Drawdown**: {analysis['Risk Metrics']['Mean Max Drawdown']}
    - **95th Percentile Max Drawdown**: {analysis['Risk Metrics']['95th Percentile Max Drawdown']}

    ### Loss Analysis
    - **Maximum Consecutive Losses**: {analysis['Loss Analysis']['Max Consecutive Losses']}
    - **Mean Consecutive Losses**: {analysis['Loss Analysis']['Mean Consecutive Losses']}
    """
    )
    return analysis, total_returns


@app.cell
def _(account_balance, np, plt, results, trade_count):
    # Enhanced path visualization with confidence intervals
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

    # Top plot: Sample paths with confidence intervals
    sample_size = min(200, len(results))
    sample_indices = np.random.choice(len(results), sample_size, replace=False)

    # Plot sample paths
    for i in sample_indices:
        ax1.plot(
            range(trade_count + 1), results[i], alpha=0.1, color="blue", linewidth=0.5
        )

    # Calculate and plot confidence intervals
    percentiles_to_plot = [5, 25, 50, 75, 95]
    colors = ["red", "orange", "green", "orange", "red"]
    alphas = [0.8, 0.6, 1.0, 0.6, 0.8]

    for p, color, alpha in zip(percentiles_to_plot, colors, alphas):
        values = np.percentile(results, p, axis=0)
        ax1.plot(
            range(trade_count + 1),
            values,
            color=color,
            alpha=alpha,
            linewidth=2,
            label=f"{p}th percentile",
        )

    # Plot starting balance
    ax1.axhline(
        y=account_balance,
        color="black",
        linestyle="--",
        alpha=0.7,
        label="Starting Balance",
    )

    ax1.set_title(
        "Monte Carlo Simulation Paths with Confidence Intervals",
        fontsize=14,
        fontweight="bold",
    )
    ax1.set_xlabel("Trade Number", fontsize=12)
    ax1.set_ylabel("Account Balance ($)", fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.ticklabel_format(style="plain", axis="y")

    # Bottom plot: Distribution of final balances
    final_balances = results[:, -1]
    ax2.hist(
        final_balances,
        bins=50,
        alpha=0.7,
        color="skyblue",
        edgecolor="black",
        density=True,
    )

    # Add vertical lines for key percentiles
    for p, color in zip(
        [5, 25, 50, 75, 95], ["red", "orange", "green", "orange", "red"]
    ):
        value = np.percentile(final_balances, p)
        ax2.axvline(
            value,
            color=color,
            linestyle="--",
            alpha=0.8,
            label=f"{p}th percentile: ${value:,.0f}",
        )

    ax2.axvline(
        account_balance,
        color="black",
        linestyle="-",
        linewidth=2,
        label=f"Starting Balance: ${account_balance:,}",
    )
    ax2.axvline(
        np.mean(final_balances),
        color="purple",
        linestyle="-",
        linewidth=2,
        label=f"Mean: ${np.mean(final_balances):,.0f}",
    )

    ax2.set_title(
        "Distribution of Final Account Balances", fontsize=14, fontweight="bold"
    )
    ax2.set_xlabel("Final Balance ($)", fontsize=12)
    ax2.set_ylabel("Density", fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.ticklabel_format(style="plain", axis="x")

    plt.tight_layout()
    plt.show()
    return


@app.cell
def _(consecutive_losses, max_drawdowns, np, plt, total_returns):
    # Additional risk analysis visualizations
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Returns distribution
    ax1.hist(
        total_returns,
        bins=50,
        alpha=0.7,
        color="lightcoral",
        edgecolor="black",
        density=True,
    )
    ax1.axvline(
        np.mean(total_returns),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {np.mean(total_returns):.2%}",
    )
    ax1.axvline(
        np.median(total_returns),
        color="blue",
        linestyle="--",
        linewidth=2,
        label=f"Median: {np.median(total_returns):.2%}",
    )
    ax1.axvline(
        0, color="black", linestyle="-", linewidth=1, alpha=0.5, label="Break-even"
    )
    ax1.set_title("Distribution of Total Returns", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Total Return", fontsize=12)
    ax1.set_ylabel("Density", fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Maximum drawdown distribution
    ax2.hist(
        max_drawdowns,
        bins=50,
        alpha=0.7,
        color="lightblue",
        edgecolor="black",
        density=True,
    )
    ax2.axvline(
        np.mean(max_drawdowns),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {np.mean(max_drawdowns):.2%}",
    )
    ax2.axvline(
        np.percentile(max_drawdowns, 95),
        color="orange",
        linestyle="--",
        linewidth=2,
        label=f"95th percentile: {np.percentile(max_drawdowns, 95):.2%}",
    )
    ax2.set_title("Distribution of Maximum Drawdowns", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Maximum Drawdown", fontsize=12)
    ax2.set_ylabel("Density", fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Consecutive losses distribution
    ax3.hist(
        consecutive_losses,
        bins=range(1, max(consecutive_losses) + 2),
        alpha=0.7,
        color="lightgreen",
        edgecolor="black",
        density=True,
    )
    ax3.axvline(
        np.mean(consecutive_losses),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {np.mean(consecutive_losses):.1f}",
    )
    ax3.axvline(
        np.max(consecutive_losses),
        color="orange",
        linestyle="--",
        linewidth=2,
        label=f"Maximum: {np.max(consecutive_losses)}",
    )
    ax3.set_title(
        "Distribution of Maximum Consecutive Losses", fontsize=14, fontweight="bold"
    )
    ax3.set_xlabel("Consecutive Losses", fontsize=12)
    ax3.set_ylabel("Density", fontsize=12)
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Risk-Return scatter plot
    ax4.scatter(max_drawdowns, total_returns, alpha=0.6, s=20, color="purple")
    ax4.axhline(0, color="black", linestyle="-", linewidth=1, alpha=0.5)
    ax4.axvline(0, color="black", linestyle="-", linewidth=1, alpha=0.5)
    ax4.set_title("Risk vs Return Scatter Plot", fontsize=14, fontweight="bold")
    ax4.set_xlabel("Maximum Drawdown", fontsize=12)
    ax4.set_ylabel("Total Return", fontsize=12)
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    return


@app.cell
def _(reward_risk, risk_pct, trade_count, win_rate):
    # Sensitivity Analysis
    print(
        f"""
    ## 🔍 Sensitivity Analysis & Strategy Insights

    ### Key Strategy Insights:

    **Expected Value Analysis:**
    - Each trade has an expected value of: (Win Rate × Reward) - (Loss Rate × Risk)
    - Expected value per trade: ({win_rate:.1%} × {reward_risk:.1f} × {risk_pct:.1%}) - ({1-win_rate:.1%} × {risk_pct:.1%}) = {win_rate * reward_risk * risk_pct - (1-win_rate) * risk_pct:.3%}
    - Over {trade_count:,} trades, expected return: {trade_count * (win_rate * reward_risk * risk_pct - (1-win_rate) * risk_pct):.1%}

    **Risk Management:**
    - Risk per trade: {risk_pct:.1%} of account balance
    - Maximum theoretical consecutive losses before 50% drawdown: {int(0.5 / risk_pct)}
    - Kelly Criterion optimal position size: {((win_rate * reward_risk) - (1-win_rate)) / reward_risk:.1%}

    **Strategy Validation:**
    - Win rate of {win_rate:.1%} with {reward_risk}:1 reward:risk ratio is {'profitable' if win_rate * reward_risk > (1-win_rate) else 'unprofitable'} in expectation
    - Break-even win rate needed: {1/(1+reward_risk):.1%}
    """
    )
    return


@app.cell
def _(analysis, np, total_returns):
    # Final Summary and Recommendations
    mean_return = np.mean(total_returns)
    volatility = np.std(total_returns)
    sharpe_ratio = analysis["Return Metrics"]["Sharpe Ratio"]
    prob_profit = float(
        analysis["Risk Metrics"]["Probability of Profit"].replace("%", "")
    )

    print(
        f"""
    ## 📋 Executive Summary & Recommendations

    ### Strategy Performance Summary:
    - **Expected Return**: {mean_return:.2%} over the trading period
    - **Volatility**: {volatility:.2%} (risk level)
    - **Risk-Adjusted Return (Sharpe)**: {sharpe_ratio}
    - **Probability of Profit**: {prob_profit:.1f}%

    ### Risk Assessment:
    {'🟢 **LOW RISK**' if volatility < 0.1 and prob_profit > 60 else '🟡 **MODERATE RISK**' if volatility < 0.2 and prob_profit > 40 else '🔴 **HIGH RISK**'}

    ### Key Recommendations:

    **For Conservative Traders:**
    - Consider reducing risk per trade to 0.5% to minimize drawdowns
    - Focus on improving win rate through better entry/exit strategies
    - Implement strict stop-losses to maintain the reward:risk ratio

    **For Aggressive Traders:**
    - Current parameters show {'positive' if mean_return > 0 else 'negative'} expected value
    - Consider position sizing based on Kelly Criterion
    - Monitor maximum consecutive losses closely

    **Risk Management:**
    - Never risk more than 1-2% of account per trade
    - Implement portfolio diversification beyond this single strategy
    - Regular review of strategy performance and parameter adjustment

    **⚠️ Important Disclaimers:**
    - Past performance does not guarantee future results
    - Market conditions can significantly impact strategy performance
    - Consider transaction costs and slippage in real trading
    - This analysis assumes perfect execution of the strategy
    """
    )
    return


if __name__ == "__main__":
    app.run()
