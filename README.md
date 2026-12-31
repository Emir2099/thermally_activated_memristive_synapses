# Energy, retention, and precision limits for thermally activated memristive synapses

Code for the computed numbers, tables and figures of the article and its Supplemental Material.

## Run

    pip install -r requirements.txt
    python check_framework.py && python check_appendix_A.py && python mc_prop2.py && python fig_data.py && python make_figures.py

Seeds are fixed. Tested with Python 3.13, NumPy 2.5, SciPy 1.18, SymPy 1.14, mpmath 1.3 and Matplotlib 3.11.

`fig_data.py` loads the functions of `check_framework.py`, reads `mc_data.json` (written by `mc_prop2.py`), writes
`fig_data.json`, and stops if a value differs from the one quoted in the text. `make_figures.py` writes `fig1` to `fig4` as PDF and PNG.

## Index: article result to script section

Labels are the ones each script prints. Table S1 to S9 are in the Supplemental Material.

| Article | Result | Script: section |
|---|---|---|
| Sec. III, Fig. 1 | isothermal feasibility, minimax energy | `check_framework.py`: 0, A, F |
| Sec. IV, Table I | heated writes with a consistent barrier | `check_framework.py`: B, E, E2, P |
| Sec. IV, Table II | sweep of thermal conductance | `check_framework.py`: S |
| Sec. IV, Table III | shortest pulse | `check_framework.py`: G, K, K2 |
| Sec. IV | collective attempt rate, cell power | `check_framework.py`: I, L |
| Sec. VIII, Table VI | barrier modulation needed by a gated cell | `check_framework.py`: C |
| Sec. V, Fig. 3 | error-budget split, three regimes | `check_framework.py`: D, H, J, J2, J3, M, N, Q |
| Sec. V, Tables S1 to S3 | bill against split, 10% bands, conductance | `check_framework.py`: I2, O, S |
| Sec. VI, Tables S4 and S5 | lumped-RC pulse, floor-binding optima | `check_framework.py`: R1, R2, T1, T2, T3, T6, T7 |
| Sec. VI, Table IV | exact pulse with cool-down | `check_framework.py`: R3, T4 |
| Sec. VI, Table S6 | exact 10% bands | `check_framework.py`: R4, T5 |
| Sec. VII, Table V, Fig. 4 | Monte Carlo of Oja's rule | `mc_prop2.py` |
| Appendix A | Proposition 1 lemmas | `check_appendix_A.py`: A1, A3b |
| Appendix B | Proposition 1b lemmas, shortest-pulse closed form | `check_appendix_A.py`: A2 |
| Appendix C, Tables S7 and S8 | noise lemma, Regimes I and II | `check_appendix_A.py`: A3, A3b |
| Appendix C | Regime III | `check_appendix_A.py`: A4 |
| Appendix D, Table S9 | lag identity, cool-down variance | `check_appendix_A.py`: A5 |
