"""
Hermes Invest Genetic Algorithm Portfolio Optimizer
Evolutionary optimization for portfolio allocation
"""
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
from utils.logger import setup_logger

logger = setup_logger("genetic")


class GeneticPortfolioOptimizer:
    """
    Genetic Algorithm for Portfolio Optimization
    
    Objective: Maximize Sharpe Ratio
    Constraints:
    - Total allocation = 100%
    - Single stock allocation ≤ 30%
    - Minimum allocation ≥ 5%
    """
    
    def __init__(
        self,
        tickers: List[str],
        population_size: int = 50,
        generations: int = 100,
        mutation_rate: float = 0.1,
        elitism_count: int = 5
    ):
        self.tickers = tickers
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.elitism_count = elitism_count
        
        # Constraints
        self.max_position_pct = 0.30  # 30% max per stock
        self.min_position_pct = 0.05  # 5% min per stock
        
    def _initialize_population(self) -> np.ndarray:
        """Create initial random portfolio weights"""
        population = []
        
        for _ in range(self.population_size):
            # Generate random weights
            weights = np.random.dirichlet(np.ones(len(self.tickers)))
            
            # Apply constraints
            weights = self._apply_constraints(weights)
            
            population.append(weights)
        
        return np.array(population)
    
    def _apply_constraints(
        self, 
        weights: np.ndarray
    ) -> np.ndarray:
        """Ensure weights meet allocation constraints"""
        # Clip to constraint range
        weights = np.clip(weights, self.min_position_pct, self.max_position_pct)
        
        # Normalize to sum to 1
        weights = weights / weights.sum()
        
        return weights
    
    def _calculate_sharpe_ratio(
        self, 
        weights: np.ndarray, 
        returns: pd.DataFrame
    ) -> float:
        """Calculate portfolio Sharpe ratio"""
        # Portfolio returns
        portfolio_returns = (returns * weights).sum(axis=1)
        
        # Calculate metrics
        mean_return = portfolio_returns.mean()
        std_return = portfolio_returns.std()
        
        # Annualize (252 trading days)
        annual_return = mean_return * 252
        annual_std = std_return * np.sqrt(252)
        
        # Risk-free rate (assume 2%)
        risk_free_rate = 0.02
        
        # Sharpe ratio
        if annual_std == 0:
            return 0
        
        sharpe = (annual_return - risk_free_rate) / annual_std
        
        return sharpe
    
    def _calculate_fitness(
        self, 
        weights: np.ndarray, 
        returns: pd.DataFrame
    ) -> float:
        """Calculate fitness score (Sharpe ratio + diversification bonus)"""
        sharpe = self._calculate_sharpe_ratio(weights, returns)
        
        # Diversification bonus (encourage spreading allocation)
        allocation_count = np.sum(weights > self.min_position_pct)
        diversification_bonus = allocation_count * 0.01
        
        # Penalty for extreme concentrations
        max_weight = np.max(weights)
        concentration_penalty = 0
        
        if max_weight > self.max_position_pct:
            concentration_penalty = (max_weight - self.max_position_pct) * 10
        
        fitness = sharpe + diversification_bonus - concentration_penalty
        
        return fitness
    
    def _select_parents(
        self, 
        population: np.ndarray, 
        fitness_scores: np.ndarray
    ) -> np.ndarray:
        """Tournament selection"""
        tournament_size = 3
        
        selected_parents = []
        
        for _ in range(len(population)):
            # Random tournament
            tournament_indices = np.random.choice(
                len(population), 
                size=tournament_size, 
                replace=False
            )
            
            # Select best from tournament
            tournament_fitness = fitness_scores[tournament_indices]
            winner_idx = tournament_indices[np.argmax(tournament_fitness)]
            
            selected_parents.append(population[winner_idx])
        
        return np.array(selected_parents)
    
    def _crossover(
        self, 
        parent1: np.ndarray, 
        parent2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Single-point crossover with constraint enforcement"""
        # Random crossover point
        crossover_point = np.random.randint(1, len(parent1))
        
        # Create children
        child1 = np.concatenate([
            parent1[:crossover_point],
            parent2[crossover_point:]
        ])
        
        child2 = np.concatenate([
            parent2[:crossover_point],
            parent1[crossover_point:]
        ])
        
        # Apply constraints
        child1 = self._apply_constraints(child1)
        child2 = self._apply_constraints(child2)
        
        return child1, child2
    
    def _mutate(
        self, 
        weights: np.ndarray
    ) -> np.ndarray:
        """Mutate weights with constraint enforcement"""
        if np.random.random() < self.mutation_rate:
            # Add small random noise
            mutation = np.random.normal(0, 0.02, len(weights))
            
            # Apply mutation
            mutated = weights + mutation
            
            # Ensure positive weights
            mutated = np.abs(mutated)
            
            # Apply constraints
            mutated = self._apply_constraints(mutated)
            
            return mutated
        
        return weights
    
    def optimize(
        self,
        historical_data: Dict[str, pd.DataFrame],
        target_return_period: int = 252
    ) -> Dict:
        """
        Run genetic algorithm optimization
        
        :param historical_data: Dictionary of ticker -> DataFrame with 'Close' prices
        :param target_return_period: Period for return calculation (default 252 days)
        :return: Dictionary with optimal weights and optimization history
        """
        logger.info(f"Starting GA optimization for {len(self.tickers)} tickers")
        
        # Calculate historical returns
        returns = pd.DataFrame()
        
        for ticker in self.tickers:
            if ticker in historical_data:
                df = historical_data[ticker]
                prices = df['Close']
                
                # Calculate log returns
                log_returns = np.log(prices / prices.shift(1))
                returns[ticker] = log_returns
        
        # Drop NaN values
        returns = returns.dropna()
        
        if len(returns) == 0:
            logger.error("No historical data available")
            return {"error": "No historical data"}
        
        # Initialize population
        population = self._initialize_population()
        
        # Storage for optimization history
        best_fitness_history = []
        average_fitness_history = []
        
        logger.info(f"Initial population created: {len(population)} portfolios")
        
        # Evolution loop
        for generation in range(self.generations):
            # Calculate fitness for each individual
            fitness_scores = np.array([
                self._calculate_fitness(individual, returns)
                for individual in population
            ])
            
            # Record history
            best_fitness = np.max(fitness_scores)
            average_fitness = np.mean(fitness_scores)
            
            best_fitness_history.append(best_fitness)
            average_fitness_history.append(average_fitness)
            
            # Log progress every 10 generations
            if generation % 10 == 0:
                logger.info(
                    f"Generation {generation}: "
                    f"Best Fitness={best_fitness:.4f}, "
                    f"Avg Fitness={average_fitness:.4f}"
                )
            
            # Selection
            parents = self._select_parents(population, fitness_scores)
            
            # Create new population
            new_population = []
            
            # Elitism: Keep best individuals
            elite_indices = np.argsort(fitness_scores)[-self.elitism_count:]
            
            for idx in elite_indices:
                new_population.append(population[idx])
            
            # Generate rest of population through crossover and mutation
            while len(new_population) < self.population_size:
                # Select parents
                parent1 = parents[np.random.randint(len(parents))]
                parent2 = parents[np.random.randint(len(parents))]
                
                # Crossover
                child1, child2 = self._crossover(parent1, parent2)
                
                # Mutation
                child1 = self._mutate(child1)
                child2 = self._mutate(child2)
                
                new_population.append(child1)
                
                if len(new_population) < self.population_size:
                    new_population.append(child2)
            
            population = np.array(new_population)
        
        # Final evaluation
        final_fitness_scores = np.array([
            self._calculate_fitness(individual, returns)
            for individual in population
        ])
        
        best_idx = np.argmax(final_fitness_scores)
        optimal_weights = population[best_idx]
        
        # Create results
        results = {
            'tickers': self.tickers,
            'optimal_weights': optimal_weights.tolist(),
            'best_fitness': float(final_fitness_scores[best_idx]),
            'best_sharpe_ratio': self._calculate_sharpe_ratio(
                optimal_weights, 
                returns
            ),
            'best_fitness_history': best_fitness_history,
            'average_fitness_history': average_fitness_history
        }
        
        # Add allocation details
        allocation = {}
        for ticker, weight in zip(self.tickers, optimal_weights):
            allocation[ticker] = {
                'weight': float(weight),
                'shares': int(weight * 1000)  # Assume HKD 1000 portfolio
            }
        
        results['allocation'] = allocation
        
        logger.info(
            f"Optimization complete! "
            f"Best Sharpe Ratio: {results['best_sharpe_ratio']:.4f}"
        )
        
        # Log allocation
        logger.info("Optimal Portfolio Allocation:")
        for ticker, info in allocation.items():
            logger.info(
                f"  {ticker}: "
                f"{info['weight']*100:.2f}% "
                f"({info['shares']} shares)"
            )
        
        return results


class GeneticParameterOptimizer:
    """Genetic algorithm for optimizing strategy parameters"""
    
    def __init__(
        self,
        ticker: str,
        parameter_ranges: Dict[str, Tuple[float, float]],
        strategy_type: str = 'mean_reversion'
    ):
        self.ticker = ticker
        self.parameter_ranges = parameter_ranges  # e.g., {'bb_period': (10, 30), 'bb_std': (1.5, 2.5)}
        self.strategy_type = strategy_type
        self.population_size = 30
        self.generations = 50
    
    def run(
        self,
        historical_data: pd.DataFrame
    ) -> Dict:
        """Optimize strategy parameters"""
        logger.info(
            f"Starting parameter optimization for {self.ticker}"
        )
        
        # Define parameter combinations to test
        parameter_combinations = self._generate_parameter_space()
        
        best_params = None
        best_score = -np.inf
        
        for params in parameter_combinations:
            # Test these parameters
            score = self._evaluate_parameters(params, historical_data)
            
            if score > best_score:
                best_score = score
                best_params = params
        
        results = {
            'ticker': self.ticker,
            'best_parameters': best_params,
            'best_score': float(best_score)
        }
        
        logger.info(
            f"Best parameters: {best_params}, "
            f"Score: {best_score:.4f}"
        )
        
        return results
    
    def _generate_parameter_space(
        self
    ) -> List[Dict]:
        """Generate parameter combinations"""
        # Simple grid search for now
        combinations = []
        
        # Generate combinations based on parameter ranges
        # In a real implementation, this would use GA
        
        for bb_period in range(15, 26):
            for bb_std in [1.8, 1.9, 2.0, 2.1, 2.2]:
                combinations.append({
                    'bb_period': bb_period,
                    'bb_std': bb_std
                })
        
        return combinations
    
    def _evaluate_parameters(
        self,
        params: Dict,
        historical_data: pd.DataFrame
    ) -> float:
        """Evaluate parameter set"""
        try:
            # Create strategy with these parameters
            from strategies.mean_reversion.strategies import BollingerBandsStrategy
            
            strategy = BollingerBandsStrategy(
                period=params['bb_period'],
                std_dev=params['bb_std']
            )
            
            # Run on historical data
            results = strategy.run(self.ticker)
            
            if 'error' in results:
                return -np.inf
            
            # Calculate backtest score
            from core.backtester import Backtester
            backtester = Backtester()
            
            df = results.get('df', historical_data)
            
            # Generate signals
            signals = df['signal']
            
            # Run backtest
            backtest_results = backtester.run_strategy(
                self.ticker, 
                signals
            )
            
            if 'error' in backtest_results:
                return -np.inf
            
            # Score based on Sharpe ratio + win rate
            sharpe = backtest_results.get('sharpe_ratio', 0)
            win_rate = backtest_results.get('win_rate', 0.5)
            
            # Combined score
            score = sharpe + win_rate
            
            return score
            
        except Exception as e:
            logger.error(f"Error evaluating params {params}: {e}")
            return -np.inf


def run_backtest(
    ticker: str,
    weights: Dict[str, float],
    historical_data: Dict[str, pd.DataFrame]
) -> Dict:
    """Run portfolio backtest with given weights"""
    logger.info(f"Running portfolio backtest for {ticker}")
    
    # Combine ticker prices with weights
    portfolio_returns = pd.Series()
    
    for ticker_name, weight in weights.items():
        if ticker_name in historical_data:
            df = historical_data[ticker_name]
            
            # Calculate returns
            prices = df['Close']
            log_returns = np.log(prices / prices.shift(1))
            
            # Weighted returns
            ticker_returns = log_returns * weight
            
            if len(portfolio_returns) == 0:
                portfolio_returns = ticker_returns
            else:
                portfolio_returns = portfolio_returns.add(
                    ticker_returns, 
                    fill_value=0
                )
    
    # Drop NaN
    portfolio_returns = portfolio_returns.dropna()
    
    if len(portfolio_returns) == 0:
        return {"error": "No portfolio returns calculated"}
    
    # Calculate portfolio metrics
    annual_return = portfolio_returns.mean() * 252
    annual_std = portfolio_returns.std() * np.sqrt(252)
    
    risk_free_rate = 0.02
    sharpe_ratio = (annual_return - risk_free_rate) / annual_std if annual_std > 0 else 0
    
    # Calculate drawdown
    cumulative = (1 + portfolio_returns).cumprod()
    peak = cumulative.cummax()
    drawdown = (cumulative - peak) / peak
    max_drawdown = drawdown.min()
    
    results = {
        'ticker': ticker,
        'annual_return': float(annual_return),
        'annual_std': float(annual_std),
        'sharpe_ratio': float(sharpe_ratio),
        'max_drawdown': float(max_drawdown)
    }
    
    logger.info(
        f"Portfolio Backtest Results: "
        f"Return={annual_return*100:.2f}%, "
        f"Sharpe={sharpe_ratio:.4f}, "
        f"Max DD={max_drawdown*100:.2f}%"
    )
    
    return results
