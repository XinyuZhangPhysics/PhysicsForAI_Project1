# Growth and decay rates

For each penalty offset and learning-rate ratio, fit the two signed projected trajectories on a common initial window. Stop before the first update for which either full displacement exceeds 1.4 times its initial norm. Average the two slopes of log projected amplitude versus update number. The twelve fits span 7–72 updates.

Run the repository verification command to collect the rates and relative L2 errors. The paper replay also reports the secant slopes for Fig. 2.
