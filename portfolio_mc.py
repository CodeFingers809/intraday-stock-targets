# Monte Carlo Portfolio Analysis

import marimo

__generated_with = "0.15.2"
app = marimo.App(width="full")


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt

    # from scipy import stats
    import warnings

    warnings.filterwarnings("ignore")
    plt.style.use("default")
    return np, plt


@app.cell
def _():
    # Parameters
    account_balance = 75000
    win_rate = 0.4
    reward_risk = 2
    risk_pct = 0.03
    trade_count = 30
    num_simulations = 1_000_000

    print(
        f"Monte Carlo Analysis: {num_simulations:,} simulations, {trade_count} trades"
    )
    return (
        account_balance,
        num_simulations,
        reward_risk,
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
    # Monte Carlo simulation
    results = []
    max_drawdowns = []
    consecutive_losses = []

    for sim in range(num_simulations):
        balance = account_balance
        balances = [balance]
        peak = balance
        max_dd = 0
        current_loss_streak = 0
        max_loss_streak = 0

        for trade in range(trade_count):
            risk_amount = balance * risk_pct
            if np.random.rand() < win_rate:
                balance += risk_amount * reward_risk
                current_loss_streak = 0
            else:
                balance -= risk_amount
                current_loss_streak += 1
                max_loss_streak = max(max_loss_streak, current_loss_streak)

            balances.append(balance)

            if balance > peak:
                peak = balance
            drawdown = (peak - balance) / peak
            max_dd = max(max_dd, drawdown)

        results.append(balances)
        max_drawdowns.append(max_dd)
        consecutive_losses.append(max_loss_streak)

    results = np.array(results)
    max_drawdowns = np.array(max_drawdowns)
    consecutive_losses = np.array(consecutive_losses)

    print("Simulation complete")
    return consecutive_losses, max_drawdowns, results


@app.cell
def _(account_balance, consecutive_losses, max_drawdowns, np, results):
    # Robust statistical analysis
    final_balances = results[:, -1]
    total_returns = (final_balances - account_balance) / account_balance

    # Robust metrics (outlier-resistant)
    median_return = np.median(total_returns)
    iqr = np.percentile(total_returns, 75) - np.percentile(total_returns, 25)
    mad = np.median(np.abs(total_returns - median_return))

    # Robust Sharpe ratio
    robust_sharpe = (median_return / mad) * np.sqrt(252) if mad > 0 else 0

    # Winsorized returns for traditional metrics
    returns_winsorized = np.clip(
        total_returns,
        np.percentile(total_returns, 5),
        np.percentile(total_returns, 95),
    )

    # Risk metrics
    var_95 = np.percentile(total_returns, 5)
    cvar_95 = np.mean(total_returns[total_returns <= var_95])
    max_dd_median = np.median(max_drawdowns)
    max_dd_95 = np.percentile(max_drawdowns, 95)

    # Probability metrics
    prob_profit = np.mean(final_balances > account_balance) * 100
    max_consecutive = np.max(consecutive_losses)

    # Display key metrics
    print(
        f"""
    Key Metrics:
    - Median Return: {median_return:.2%}
    - IQR: {iqr:.2%}
    - Robust Sharpe: {robust_sharpe:.3f}
    - VaR (95%): {var_95:.2%}
    - CVaR (95%): {cvar_95:.2%}
    - Max DD (median): {max_dd_median:.2%}
    - Max DD (95%): {max_dd_95:.2%}
    - Prob Profit: {prob_profit:.1f}%
    - Max Consecutive Losses: {max_consecutive}
    """
    )
    return (total_returns,)


@app.cell
def _(account_balance, np, plt, results, total_returns, trade_count):
    # Clean visualizations
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Paths with percentiles
    sample_size = min(100, len(results))
    sample_indices = np.random.choice(len(results), sample_size, replace=False)

    for i in sample_indices:
        ax1.plot(
            range(trade_count + 1),
            results[i],
            alpha=0.1,
            color="blue",
            linewidth=0.5,
        )

    # Key percentiles
    for p, color in zip(
        [5, 25, 50, 75, 95], ["red", "orange", "green", "orange", "red"]
    ):
        values = np.percentile(results, p, axis=0)
        ax1.plot(
            range(trade_count + 1),
            values,
            color=color,
            linewidth=2,
            label=f"{p}th",
        )

    ax1.axhline(y=account_balance, color="black", linestyle="--", alpha=0.7)
    ax1.set_title("Simulation Paths")
    ax1.set_xlabel("Trade Number")
    ax1.set_ylabel("Balance ($)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Returns distribution
    ax2.hist(
        total_returns,
        bins=50,
        alpha=0.7,
        color="skyblue",
        edgecolor="black",
        density=True,
    )
    ax2.axvline(
        np.median(total_returns),
        color="red",
        linestyle="--",
        linewidth=2,
        label="Median",
    )
    ax2.axvline(0, color="black", linestyle="-", alpha=0.5, label="Break-even")
    ax2.set_title("Returns Distribution")
    ax2.set_xlabel("Total Return")
    ax2.set_ylabel("Density")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
