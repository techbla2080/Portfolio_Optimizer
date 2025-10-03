# 📊 Portfolio Optimization Tool

A professional-grade Python application that implements **Modern Portfolio Theory (MPT)** to optimize asset allocation using mean-variance optimization. Built for asset managers, wealth advisors, and quantitative analysts.

![Python](https://img.shields.io/badge/python-3.13-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 🎯 Overview

This tool helps investors construct optimal portfolios by:
- Maximizing risk-adjusted returns (Sharpe Ratio)
- Minimizing portfolio volatility
- Achieving target returns with minimum risk
- Visualizing the efficient frontier

## ✨ Features

### Core Functionality
- **Multiple Optimization Strategies**
  - Maximum Sharpe Ratio (best risk-adjusted returns)
  - Minimum Variance (lowest risk)
  - Target Return (custom return with minimum risk)

- **Data Integration**
  - Automatic fetching of historical stock data via Yahoo Finance
  - Retry logic for robust data downloads
  - Support for multiple tickers simultaneously

- **Advanced Analytics**
  - Calculates annualized returns and volatility
  - Computes correlation matrices
  - Generates covariance matrices
  - Sharpe ratio optimization

- **Visualization**
  - Beautiful efficient frontier plots
  - Individual asset positioning
  - Optimal portfolio markers
  - Color-coded Sharpe ratios

### Professional Output
- Clean, formatted portfolio allocation tables
- Detailed performance metrics
- Weight distribution by asset
- Risk-return statistics

## 🚀 Quick Start

### Prerequisites
- Python 3.13 or higher
- pip package manager

### Installation

1. **Clone or download the project**
```bash
cd Portfolio_Optimizer
```

2. **Create virtual environment**
```bash
# Windows
py -3.13 -m venv venv

# macOS/Linux
python3 -m venv venv
```

3. **Activate virtual environment**
```bash
# Windows PowerShell
.\venv\Scripts\Activate.ps1

# Windows Command Prompt
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

4. **Install dependencies**
```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install numpy pandas yfinance cvxpy matplotlib
```

### Usage

Run the optimizer with default settings:
```bash
python portfolio_optimizer.py
```

## 📖 How It Works

### The Mathematics

The portfolio optimizer uses **Markowitz Mean-Variance Optimization**:

1. **Expected Return**: 
   - Portfolio Return = Σ(wi × ri)
   - where wi = weight of asset i, ri = expected return of asset i

2. **Portfolio Variance**:
   - σp² = wᵀ Σ w
   - where Σ = covariance matrix

3. **Sharpe Ratio**:
   - SR = (Rp - Rf) / σp
   - where Rp = portfolio return, Rf = risk-free rate, σp = portfolio volatility

### Optimization Problems Solved

**1. Maximum Sharpe Ratio**
```
maximize: (Rp - Rf) / σp
subject to: Σwi = 1, wi ≥ 0
```

**2. Minimum Variance**
```
minimize: σp²
subject to: Σwi = 1, wi ≥ 0
```

**3. Target Return**
```
minimize: σp²
subject to: Σwi = 1, wi ≥ 0, Rp ≥ target
```

## 🔧 Customization

### Modify Stock Tickers

Edit the `tickers` list in `portfolio_optimizer.py`:
```python
tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'JPM', 'V', 'JNJ']
```

### Adjust Time Period

Change the date range:
```python
end_date = datetime.now()
start_date = end_date - timedelta(days=2*365)  # 2 years of data
```

### Set Risk-Free Rate

Modify the risk-free rate (default 4%):
```python
optimizer = PortfolioOptimizer(
    tickers=tickers,
    start_date=start_date,
    end_date=end_date,
    risk_free_rate=0.04  # 4% annual risk-free rate
)
```

### Change Target Return

Adjust target return for optimization:
```python
target_weights, target_perf = optimizer.optimize_target_return(0.15)  # 15% target
```

## 📊 Output Examples

### Console Output
```
============================================================
Maximum Sharpe Ratio Allocation & Performance
============================================================

Asset Allocation:
  Ticker     Weight  Weight %
    AAPL  0.256789     25.68
    MSFT  0.234567     23.46
   GOOGL  0.189012     18.90
    AMZN  0.156789     15.68
   TSLA  0.098765      9.88
     JPM  0.045678      4.57
       V  0.012345      1.23
     JNJ  0.006055      0.61

Portfolio Performance:
  Expected Annual Return: 18.45%
  Annual Volatility (Risk): 22.34%
  Sharpe Ratio: 0.647
  Risk-Free Rate: 4.00%
============================================================
```

### Visual Output
- Efficient frontier curve with color-coded Sharpe ratios
- Individual asset risk-return positions
- Optimal portfolios marked with distinct symbols
- Professional matplotlib visualization

## 🎯 Target Clients

This tool is designed for:

### Asset Managers
- Construct diversified portfolios for institutional clients
- Optimize asset allocation strategies
- Demonstrate quantitative investment approach

### Wealth Advisors
- Provide data-driven portfolio recommendations
- Show risk-return tradeoffs to clients
- Justify allocation decisions with mathematical rigor

### Quantitative Analysts
- Research portfolio construction techniques
- Backtest investment strategies
- Analyze historical risk-return relationships

### Individual Investors
- Make informed portfolio decisions
- Understand diversification benefits
- Optimize personal investment allocations

## 📚 Technical Stack

- **Python 3.13**: Core programming language
- **NumPy**: Numerical computations
- **Pandas**: Data manipulation and analysis
- **yfinance**: Historical market data fetching
- **cvxpy**: Convex optimization solver
- **Matplotlib**: Data visualization

## 🔍 Key Concepts

### Modern Portfolio Theory (MPT)
Introduced by Harry Markowitz in 1952, MPT demonstrates that an investor can construct a portfolio of multiple assets that maximizes returns for a given level of risk.

### Efficient Frontier
The efficient frontier represents the set of optimal portfolios offering the highest expected return for each level of risk or the lowest risk for each level of expected return.

### Sharpe Ratio
Developed by William Sharpe, this ratio measures risk-adjusted returns. Higher Sharpe ratios indicate better risk-adjusted performance.

### Diversification
By combining assets with low or negative correlations, investors can reduce portfolio volatility without sacrificing returns.

## ⚙️ Advanced Features

### Add Constraints

You can extend the optimizer to add:
- **Sector constraints**: Limit exposure to specific sectors
- **Individual asset caps**: Maximum weight per asset
- **Minimum holding requirements**: Ensure minimum diversification
- **Long-short portfolios**: Allow short positions

Example:
```python
constraints = [
    cp.sum(weights) == 1,
    weights >= 0.05,  # Minimum 5% per asset
    weights <= 0.30   # Maximum 30% per asset
]
```

### Monte Carlo Simulation

Add random portfolio generation for comparison:
```python
def monte_carlo_portfolios(self, num_simulations=10000):
    results = []
    for _ in range(num_simulations):
        weights = np.random.random(len(self.tickers))
        weights /= weights.sum()
        ret, vol, sharpe = self.portfolio_performance(weights)
        results.append({'return': ret, 'volatility': vol, 'sharpe': sharpe})
    return pd.DataFrame(results)
```

## 🐛 Troubleshooting

### Data Download Issues
If stocks fail to download:
- Check internet connection
- Verify ticker symbols are correct
- The tool automatically retries 3 times with 30-second timeout
- Failed tickers are automatically excluded

### Optimization Errors
If optimization fails:
- Ensure sufficient historical data (minimum 1 year recommended)
- Check for NaN values in returns
- Verify covariance matrix is valid (positive semi-definite)

### PowerShell Execution Policy Error
```bash
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## 📈 Future Enhancements

Potential additions:
- [ ] Black-Litterman model integration
- [ ] Multi-period optimization
- [ ] Transaction cost modeling
- [ ] Tax-aware optimization
- [ ] Risk parity portfolios
- [ ] Backtesting framework
- [ ] PDF report generation
- [ ] Web dashboard interface
- [ ] Real-time portfolio tracking
- [ ] Machine learning return predictions

## 📄 License

This project is licensed under the MIT License - free to use for personal and commercial purposes.

## 👨‍💻 Author

Built with ❤️ for quantitative finance enthusiasts

## 🙏 Acknowledgments

- Harry Markowitz for Modern Portfolio Theory
- William Sharpe for the Sharpe Ratio
- Yahoo Finance for free historical data
- The open-source Python community

## 📞 Support

For questions or issues:
- Open an issue on GitHub
- Check documentation at the top of `portfolio_optimizer.py`
- Review the code comments for implementation details

---

**⚠️ Disclaimer**: This tool is for educational and research purposes. Past performance does not guarantee future results. Always consult with a licensed financial advisor before making investment decisions.