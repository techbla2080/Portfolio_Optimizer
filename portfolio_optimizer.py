import numpy as np
import pandas as pd
import yfinance as yf
import cvxpy as cp
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

class PortfolioOptimizer:
    def __init__(self, tickers, start_date, end_date, risk_free_rate=0.02):
        """
        Initialize Portfolio Optimizer
        
        Args:
            tickers: List of stock tickers
            start_date: Start date for historical data
            end_date: End date for historical data
            risk_free_rate: Annual risk-free rate (default 2%)
        """
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date
        self.risk_free_rate = risk_free_rate
        self.prices = None
        self.returns = None
        self.mean_returns = None
        self.cov_matrix = None
        
    def fetch_data(self):
        """Fetch historical price data from Yahoo Finance"""
        print(f"Fetching data for {self.tickers}...")
        
        # Try downloading with retries
        max_retries = 3
        for attempt in range(max_retries):
            try:
                data = yf.download(
                    self.tickers,
                    start=self.start_date,
                    end=self.end_date,
                    auto_adjust=True,
                    progress=False,
                    timeout=30
                )
                
                # When multiple tickers are requested, columns are a MultiIndex (OHLCV)
                # Select the Close level which represents adjusted close with auto_adjust=True
                if isinstance(data.columns, pd.MultiIndex):
                    self.prices = data['Close']
                else:
                    # Single ticker returns a regular DataFrame; take its Close column
                    self.prices = data[['Close']]
                
                if isinstance(self.prices, pd.Series):
                    self.prices = self.prices.to_frame()
                
                # Drop columns with all NaN values (failed downloads)
                self.prices = self.prices.dropna(axis=1, how='all')
                
                # Update tickers list to only include successfully downloaded ones
                self.tickers = list(self.prices.columns)
                
                if len(self.tickers) == 0:
                    raise ValueError("No data downloaded successfully")
                
                print(f"Data fetched successfully! Shape: {self.prices.shape}")
                print(f"Successfully downloaded: {self.tickers}")
                return self.prices
                
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Attempt {attempt + 1} failed. Retrying...")
                else:
                    raise Exception(f"Failed to download data after {max_retries} attempts: {str(e)}")
    
    def calculate_returns(self):
        """Calculate daily returns and statistics"""
        self.returns = self.prices.pct_change().dropna()
        
        # Annualized statistics (252 trading days)
        self.mean_returns = self.returns.mean() * 252
        self.cov_matrix = self.returns.cov() * 252
        
        print("\nAnnualized Expected Returns:")
        print(self.mean_returns)
        return self.returns
    
    def portfolio_performance(self, weights):
        """
        Calculate portfolio return and volatility
        
        Args:
            weights: Array of portfolio weights
            
        Returns:
            portfolio_return: Expected annual return
            portfolio_std: Annual volatility (standard deviation)
            sharpe_ratio: Sharpe ratio
        """
        portfolio_return = np.dot(weights, self.mean_returns)
        portfolio_std = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_std
        
        return portfolio_return, portfolio_std, sharpe_ratio
    
    def optimize_max_sharpe(self):
        """
        Optimize portfolio for maximum Sharpe ratio
        
        Returns:
            optimal_weights: Optimal portfolio weights
            performance: Dictionary with return, volatility, and Sharpe ratio
        """
        n = len(self.mean_returns)
        
        # Decision variable: portfolio weights
        weights = cp.Variable(n)
        
        # Portfolio return and risk
        portfolio_return = self.mean_returns.values @ weights
        portfolio_risk = cp.quad_form(weights, self.cov_matrix.values)
        
        # Objective: Maximize Sharpe Ratio (minimize negative Sharpe)
        # We use a trick: maximize return/risk by fixing risk = 1
        objective = cp.Maximize(portfolio_return - self.risk_free_rate)
        
        # Constraints
        constraints = [
            cp.sum(weights) == 1,  # Weights sum to 1
            weights >= 0,  # No short selling
            cp.quad_form(weights, self.cov_matrix.values) <= 1  # Risk constraint
        ]
        
        # Solve
        problem = cp.Problem(objective, constraints)
        problem.solve()
        
        # Normalize weights (since we constrained variance)
        optimal_weights = weights.value
        optimal_weights = optimal_weights / np.sum(optimal_weights)
        
        # Calculate performance
        ret, vol, sharpe = self.portfolio_performance(optimal_weights)
        
        performance = {
            'return': ret,
            'volatility': vol,
            'sharpe_ratio': sharpe
        }
        
        return optimal_weights, performance
    
    def optimize_min_variance(self):
        """
        Optimize portfolio for minimum variance
        
        Returns:
            optimal_weights: Optimal portfolio weights
            performance: Dictionary with return, volatility, and Sharpe ratio
        """
        n = len(self.mean_returns)
        weights = cp.Variable(n)
        
        # Objective: Minimize variance
        portfolio_variance = cp.quad_form(weights, self.cov_matrix.values)
        objective = cp.Minimize(portfolio_variance)
        
        # Constraints
        constraints = [
            cp.sum(weights) == 1,
            weights >= 0
        ]
        
        problem = cp.Problem(objective, constraints)
        problem.solve()
        
        optimal_weights = weights.value
        ret, vol, sharpe = self.portfolio_performance(optimal_weights)
        
        performance = {
            'return': ret,
            'volatility': vol,
            'sharpe_ratio': sharpe
        }
        
        return optimal_weights, performance
    
    def optimize_target_return(self, target_return):
        """
        Optimize portfolio for target return with minimum risk
        
        Args:
            target_return: Target annual return
            
        Returns:
            optimal_weights: Optimal portfolio weights
            performance: Dictionary with return, volatility, and Sharpe ratio
        """
        n = len(self.mean_returns)
        weights = cp.Variable(n)
        
        # Portfolio metrics
        portfolio_return = self.mean_returns.values @ weights
        portfolio_variance = cp.quad_form(weights, self.cov_matrix.values)
        
        # Objective: Minimize variance
        objective = cp.Minimize(portfolio_variance)
        
        # Constraints
        constraints = [
            cp.sum(weights) == 1,
            weights >= 0,
            portfolio_return >= target_return
        ]
        
        problem = cp.Problem(objective, constraints)
        
        try:
            problem.solve()
            optimal_weights = weights.value
            ret, vol, sharpe = self.portfolio_performance(optimal_weights)
            
            performance = {
                'return': ret,
                'volatility': vol,
                'sharpe_ratio': sharpe
            }
            
            return optimal_weights, performance
        except:
            print(f"Cannot achieve target return of {target_return:.2%}")
            return None, None
    
    def generate_efficient_frontier(self, num_portfolios=100):
        """
        Generate efficient frontier
        
        Args:
            num_portfolios: Number of portfolios to generate
            
        Returns:
            DataFrame with returns, volatilities, and Sharpe ratios
        """
        min_ret = self.mean_returns.min()
        max_ret = self.mean_returns.max()
        target_returns = np.linspace(min_ret, max_ret, num_portfolios)
        
        efficient_portfolios = []
        
        for target_ret in target_returns:
            weights, perf = self.optimize_target_return(target_ret)
            if weights is not None:
                efficient_portfolios.append({
                    'Return': perf['return'],
                    'Volatility': perf['volatility'],
                    'Sharpe': perf['sharpe_ratio']
                })
        
        return pd.DataFrame(efficient_portfolios)
    
    def plot_efficient_frontier(self, show_assets=True):
        """Plot the efficient frontier"""
        print("\nGenerating efficient frontier...")
        ef_data = self.generate_efficient_frontier(50)
        
        plt.figure(figsize=(12, 8))
        
        # Plot efficient frontier
        plt.scatter(ef_data['Volatility'], ef_data['Return'], 
                   c=ef_data['Sharpe'], cmap='viridis', 
                   marker='o', s=50, alpha=0.8, label='Efficient Frontier')
        plt.colorbar(label='Sharpe Ratio')
        
        # Plot individual assets
        if show_assets:
            asset_vols = np.sqrt(np.diag(self.cov_matrix))
            plt.scatter(asset_vols, self.mean_returns, 
                       marker='X', color='red', s=200, 
                       label='Individual Assets', zorder=3)
            
            for i, ticker in enumerate(self.tickers):
                plt.annotate(ticker, 
                           (asset_vols[i], self.mean_returns[i]),
                           xytext=(10, 10), textcoords='offset points',
                           fontsize=10, fontweight='bold')
        
        # Plot max Sharpe portfolio
        max_sharpe_weights, max_sharpe_perf = self.optimize_max_sharpe()
        plt.scatter(max_sharpe_perf['volatility'], max_sharpe_perf['return'],
                   marker='*', color='gold', s=500, 
                   edgecolors='black', linewidths=2,
                   label=f"Max Sharpe (SR={max_sharpe_perf['sharpe_ratio']:.2f})",
                   zorder=4)
        
        # Plot min variance portfolio
        min_var_weights, min_var_perf = self.optimize_min_variance()
        plt.scatter(min_var_perf['volatility'], min_var_perf['return'],
                   marker='P', color='lime', s=300,
                   edgecolors='black', linewidths=2,
                   label='Min Variance',
                   zorder=4)
        
        plt.xlabel('Volatility (Risk)', fontsize=12)
        plt.ylabel('Expected Return', fontsize=12)
        plt.title('Efficient Frontier - Portfolio Optimization', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def display_portfolio_summary(self, weights, performance, portfolio_name="Portfolio"):
        """Display portfolio allocation and performance"""
        print(f"\n{'='*60}")
        print(f"{portfolio_name} Allocation & Performance")
        print(f"{'='*60}")
        
        allocation_df = pd.DataFrame({
            'Ticker': self.tickers,
            'Weight': weights,
            'Weight %': weights * 100
        }).sort_values('Weight', ascending=False)
        
        print("\nAsset Allocation:")
        print(allocation_df.to_string(index=False))
        
        print(f"\nPortfolio Performance:")
        print(f"  Expected Annual Return: {performance['return']:.2%}")
        print(f"  Annual Volatility (Risk): {performance['volatility']:.2%}")
        print(f"  Sharpe Ratio: {performance['sharpe_ratio']:.3f}")
        print(f"  Risk-Free Rate: {self.risk_free_rate:.2%}")
        print(f"{'='*60}\n")


# Example Usage
if __name__ == "__main__":
    # Define portfolio
    tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'JPM', 'V', 'JNJ']
    
    # Date range (last 2 years)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=2*365)
    
    # Initialize optimizer
    optimizer = PortfolioOptimizer(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        risk_free_rate=0.04  # 4% risk-free rate
    )
    
    # Fetch data and calculate returns
    optimizer.fetch_data()
    optimizer.calculate_returns()
    
    # Optimize for Maximum Sharpe Ratio
    max_sharpe_weights, max_sharpe_perf = optimizer.optimize_max_sharpe()
    optimizer.display_portfolio_summary(max_sharpe_weights, max_sharpe_perf, "Maximum Sharpe Ratio")
    
    # Optimize for Minimum Variance
    min_var_weights, min_var_perf = optimizer.optimize_min_variance()
    optimizer.display_portfolio_summary(min_var_weights, min_var_perf, "Minimum Variance")
    
    # Optimize for Target Return (e.g., 15%)
    target_weights, target_perf = optimizer.optimize_target_return(0.15)
    if target_weights is not None:
        optimizer.display_portfolio_summary(target_weights, target_perf, "Target Return (15%)")
    
    # Plot Efficient Frontier
    optimizer.plot_efficient_frontier()