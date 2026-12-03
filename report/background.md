# American exercise and the European benchmark

SPY is the SPDR S&P 500 ETF Trust. Its listed American calls and puts may be exercised before expiration. For a call, receiving a dividend can make exercise shortly before an ex-dividend date attractive when the gain exceeds the remaining option time value and the cost of paying the strike early. For a sufficiently deep in-the-money put, receiving the strike sooner can outweigh the value of retaining the option.

At each step of length Δt, the Cox–Ross–Rubinstein tree uses u = exp(σ√Δt), d = 1/u and risk-neutral probability p = [exp((r − q)Δt) − d]/(u − d). Backward induction starts from the payoff at expiry and discounts the expected option value at exp(−rΔt). At each American node the option value is the greater of exercise and continuation. The European tree uses continuation at every pre-expiry node. Black–Scholes with continuous yield q provides the closed-form European benchmark under matching inputs (Cox et al., 1979). See Black and Scholes (1973) and Hull (11th ed.) for the European benchmark and exercise conventions.

We obtained the historical SPY option bid and ask quotes for the delta-hedging analysis from the Bloomberg Terminal in the Hanlon Financial Systems Lab.

[References](references.md)
