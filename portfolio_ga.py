import numpy as np #numerical computation (vectors, dot products)
import pandas as pd #data handling (prices, returns, covariance)
import pygad #Genetic Algorithm framework
import matplotlib.pyplot as plt #visualization of portfolio weights



# -----------------------------
# Load Data
# -----------------------------
prices = pd.read_csv("data/prices.csv", index_col="Date")
returns = prices.pct_change().dropna()  #compute daily return % (today price - yesterday price )/ yesterday price
#Returns are stationary, prices are not , Portfolio theory works on returns, not prices

mean_returns = returns.mean()
#Computes average daily return for each asset , Used to estimate expected portfolio return
cov_matrix = returns.cov()
#it calculate covariance matrix of all stocks
#           AAPL     MSFT    GOOGL    AMZN
# AAPL   0.00012  0.00009  0.00008  0.00007
# MSFT   0.00009  0.00015  0.00010  0.00009
# GOOGL  0.00008  0.00010  0.00018  0.00011
# AMZN   0.00007  0.00009  0.00011  0.00020

#High covariance → less diversification benefit, Low covariance → better diversification

risk_free_rate = 0.02   # daily RF rate. generally 252 trading days are there in year
#2% assumed annual risk-free rate , Converted to daily rate. Used in Sharpe Ratio

num_assets = len(mean_returns) #4

# -----------------------------
# Fitness Function
# -----------------------------
#Evaluates how good a portfolio is using Genetic algp
def fitness_function(ga_instance, solution, solution_idx):
    weights = np.array(solution) #GA outputs random numbers, Normalize so weights sum to 1 , Enforces budget constraint
    #initally solution, weight will be random, GA will slowly refine them

    MAX_WEIGHT = 0.4 #max 40% allocated to single stock

    #remove negative weights which indicate short selling. we want to retain long term
    weights = np.clip(weights, 0, None)

    # Avoid invalid portfolios
    if np.sum(weights) == 0:
        return -1e6

    # Constraint: weights sum to 1
    weights = weights / np.sum(weights) #Normalize so weights sum to 1

    # enforce max 40% AFTER normalization
    if np.any(weights > MAX_WEIGHT):
        return -1e6

    # Annualized portfolio return
    portfolio_return = np.sum(mean_returns * weights) * 252

    # Annualized portfolio volatility
    portfolio_volatility = np.sqrt(
        np.dot(weights.T, np.dot(cov_matrix, weights))
    ) * np.sqrt(252)

    # Avoid division by zero
    if portfolio_volatility == 0:
        return -1e6

    sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility
    #Measures risk-adjusted return, Higher Sharpe = better portfolio

    return sharpe_ratio

# -----------------------------
# GA (Genetic Algo) Configuration
# -----------------------------
ga = pygad.GA(
    num_generations=300, #number of generation
    num_parents_mating=20, #top 20 solutions will be selected to reproduce
    fitness_func=fitness_function,
    sol_per_pop=50, #50 portfolio will be evaluated in each time. Portfolio 1 → [0.10, 0.30, 0.40, 0.20]
    num_genes=num_assets,# 4 in our case
    init_range_low=0, #Initial portfolio weights are randomly generated between 0 and 1
    init_range_high=1, #Initial portfolio weights are randomly generated between 0 and 1
    parent_selection_type="sss", #Only a few new offspring replace the worst solutions , Best solutions survive across generations
    crossover_type="single_point", # Two parent portfolios exchange genes at one random point. parent1 [0.20 | 0.30 0.25 0.25] Parent2 [0.10 | 0.40 0.20 0.30] child [0.20 0.40 0.20 0.30]
    mutation_type="random", #Random genes are slightly changed. Before: [0.20, 0.40, 0.20, 0.20] . After:  [0.20, 0.55, 0.20, 0.20]
    mutation_percent_genes=20 #20% of genes mutate per solution. If 4 assets (stocks) → 1 gene mutates
)

# -----------------------------
# Run GA
# -----------------------------
ga.run()

solution, solution_fitness, _ = ga.best_solution()
weights = np.array(solution)

MAX_WEIGHT = 0.4 #max 40% allocated to single stock

# Enforce long-only constraint (SAME as fitness function)
weights = np.clip(weights, 0, None)

if np.sum(weights) == 0:
    raise ValueError("Invalid portfolio: all weights are zero")

weights = weights / np.sum(weights)

# enforce max 40% AFTER normalization
if np.any(weights > MAX_WEIGHT):
    raise ValueError("Final solution violates max weight constraint")

# -----------------------------
# Results
# -----------------------------
portfolio_return = np.sum(mean_returns * weights) * 252
portfolio_volatility = np.sqrt(
    np.dot(weights.T, np.dot(cov_matrix, weights))
) * np.sqrt(252)

sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility

print("\nOptimal Portfolio Weights:")
for stock, weight in zip(prices.columns, weights):
    print(f"{stock}: {weight:.2%}")

print(f"\nExpected Annual Return: {portfolio_return:.2%}")
print(f"Annual Volatility: {portfolio_volatility:.2%}")
print(f"Sharpe Ratio: {sharpe_ratio:.2f}")

# -----------------------------
# Plot Weights
# -----------------------------
plt.figure(figsize=(8, 5))
plt.bar(prices.columns, weights)
plt.title("Optimized Portfolio Allocation (GA)")
plt.ylabel("Weight")
plt.xlabel("Assets")
plt.show()
