### In this project we use Genetic algorithm to optimize portfolio. In our portfolio 60 days 4 stocks data is used. 
### Optimizing portfolio means finding exact weight for % allocation of stocks
### we use Sharpe ratio to decide how good weights are, higher sharpe , better portfolio. fitness_function in code calculates this.
### then we use python genetic algo library pygad, pass all required parameters to it along with fitness_function.
### Genetic algo runs for 300 generation. in each generation it evaluates 50 portfolio {Ex. [0.10, 0.30, 0.40, 0.20]} and selects best 20
### It uses technique such as crossover: Two parent portfolios exchange genes at one random point. parent1 [0.20 | 0.30 0.25 0.25] Parent2 [0.10 | 0.40 0.20 0.30] child [0.20 0.40 0.20 0.30]
### It uses technique such as mutation: #Random genes are slightly changed. Before: [0.20, 0.40, 0.20, 0.20] . After:  [0.20, 0.55, 0.20, 0.20]
### and generate optimized solution. We have enforced contraint to not allocate more than 40% to single asset

### summary :  Built a portfolio optimization system using Genetic Algorithms to maximize Sharpe ratio under real-world constraints such as long-only, full investment, and position limits.
##### Covariance martrix looks like
![img_1.png](img_1.png)

##### Portfolio risk is calculated like below, for which covariance matrix is used
![img.png](img.png)

##### How to run
- python portfolio_ga.py

##### Output
![img_2.png](img_2.png)

##### Note: in industry various methods are used for portfolio optimization such as 
- Mean–Variance / Markowitz (FOUNDATION)
- Constrained Quadratic Programming (MOST COMMON)
- Risk-Based Optimization (VERY POPULAR
- Factor-Based Optimization (MODERN STANDARD)
- Heuristic / Metaheuristic Methods (NICHE, but REAL)
- 