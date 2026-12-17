# Model and verification

## Ranking mixture

Let $T_m=S_m\cup\{0\}$ be the options in assortment $m$, including the outside option $0$. A ranking $r$ induces a column $A^r$. Its entry $A^r_{im}$ is one when $i$ is first in $T_m$ and zero otherwise. For transaction shares $v_{im}$, fit nonnegative ranking weights $\lambda_r$ summing to one.

```math
\begin{aligned}
\min\quad &\sum_{m,i\in T_m}(e^+_{im}+e^-_{im})\\
\text{subject to}\quad
&\sum_r A^r_{im}\lambda_r + e^+_{im} - e^-_{im} = v_{im} && \forall m,i\in T_m,\\
&\sum_r\lambda_r=1,\\
&\lambda,e^+,e^-\geq0.
\end{aligned}
```

The slack variables give the absolute fitting error. Rankings that make identical choices on all observed assortments give the same column and can share one LP variable. With $n$ products there are $(n+1)!$ rankings before deduplication.

## Pricing and stopping

Let $\alpha_{im}$ and $\nu$ be the dual variables for the share and weight-sum constraints. A column has score $s(r)=\sum_{im}\alpha_{im}A^r_{im}+\nu$, the negative of its reduced cost. Pricing maximizes $s(r)$.

The original pricing MILP uses pairwise ranking variables constrained by antisymmetry and transitivity. It forces the winning option in each assortment to outrank every other available option. Each feasible solution describes a strict ranking, and every ranking gives a feasible solution.

The current exact dynamic program works from the set of remaining options. Placing option $i$ next earns the dual reward for each assortment that contains $i$ and whose options all remain. Each assortment contributes once. The remaining set determines future rewards, so retaining the top distinct suffix patterns at each state is sufficient for top-$k$ pricing. The state space grows exponentially in the number of options.

```text
Initialize the restricted master with one real ranking.
Repeat:
    Solve the restricted master and read alpha and nu.
    Return the fit if its L1 error is zero.
    Price the best distinct columns using alpha and nu.
    Return the fit if the best score is at most the tolerance.
    Add one or several positive-score columns.
    For penalized selection, optimize over the candidate batch first.
    Stop with a penalty status if that step selects no columns.
```

When the best score is nonpositive, the restricted dual is feasible for the full LP. With best score $\rho>0$, reducing $\nu$ by $\rho$ makes the dual feasible. Thus $\rho$ bounds the remaining objective gap in exact arithmetic. The numerical tolerance defaults to $10^{-8}$.

Subset selection minimizes the L1 error plus a charge per selected new column. Each candidate’s weight is bounded by its binary selection indicator. A penalty stop can occur before the reduced-cost condition holds.

## Verification

The tests compare exact pricing against exhaustive ranking enumeration, check a zero-error fit and a regularity violation with L1 optimum 2, and exercise the penalty stop. The benchmark also checks single and multiple pricing against the exhaustive LP. An independent check on a four-product instance showed that the restricted objective can stay at 4.40 while exact pricing still finds a score of 2.00. Continuing pricing reached the exhaustive optimum of 4.00. A flat restricted objective therefore gives insufficient evidence to stop.

## Reference

Morabit, M., Desaulniers, G., and Lodi, A. (2021). Machine-Learning–Based Column Selection for Column Generation. *Transportation Science*, 55(4), 815–831. [DOI](https://doi.org/10.1287/trsc.2021.1045)
