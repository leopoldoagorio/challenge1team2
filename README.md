# Resilient Supplier Portfolios for Public Food Procurement

**The Ground States** — Quantum Computing for Food Security & Environmental Protection hackathon (LNCC), Challenge 1.

A public buyer in Brazil's semi-arid Northeast (school meals, PNAE; food aid, PAA) must contract a fixed number of
family-farming suppliers per crop (beans, maize, cassava). Droughts make many suppliers fail in the same year:
in 2016, 71% of the 86 candidate suppliers lost more than half of their harvest. We choose the basket of suppliers
whose bad years **differ**, by minimising the covariance of their yields, written as a QUBO and solved with QAOA.

Slides: [`slides/presentation_handout.pdf`](slides/presentation_handout.pdf)

## Approach

1. **Risk.** A supplier is a (microregion, crop) pair with 35 years (1990–2024) of yield deviations from trend.
   The risk of contracting suppliers *i* and *j* together is the covariance `w_ij = Cov(d_i, d_j)`.
2. **QUBO.** With `x_i = 1` when supplier *i* is contracted and `T_c` the quota of crop *c*,

   ```
   C(x) = sum_ij w_ij x_i x_j  +  B sum_c (sum_{i in c} x_i - T_c)^2  =  x' Q x + const      (B = 2)
   ```

3. **Ising.** `x_i = (1 - Z_i)/2` maps the QUBO to `H = sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j`, one qubit per
   supplier. Its ground state is the safest basket.
4. **QAOA.** p = 3 layers, angles tuned by COBYLA, sampled with 4096 shots on Qiskit Aer (MPS simulator).
5. **Evaluation.** `L50` = number of the 35 historical years in which the basket delivers less than 50% of its
   contracted supply (mean deviation below −0.5). Lower is better.

## Results

| instance | suppliers | valid baskets | L50, lowest-covariance basket | L50, average valid basket |
|---|---:|---:|---:|---:|
| small  | 12 | 96 | **3** | 3.8 |
| medium | 26 | 59,400 | **0** | 2.7 |
| full   | 86 | 1.1 × 10^15 | beyond brute force | |

On the small instance (12 qubits), QAOA's lowest-energy sample is the exact brute-force optimum
(energy −14.779, same basket: Garanhuns beans, Vale do Ipojuca maize, Pajeú and Garanhuns cassava).

## Repository layout

```
data/                     challenge data (IBGE PAM yields, PE and PB, 1990-2024) and the organisers' build script
analysis/
  common.py               load instances, covariance, enumerate valid baskets, L50
  eda.ipynb               exploratory analysis: variability per crop, correlation between suppliers and regions
  failures.ipynb          loss50 events: which years and which suppliers fail
  generate_qubo.py        covariance QUBO  ->  qubo/qubo_cov_<instance>.json
  make_slide_figures.py   failure years, risk graph, QUBO matrices; prints the L50 table above
  make_pair_maps.py       maps and series of the most / least covarying supplier pairs
  geo/                    IBGE region outlines for the maps
qubo/                     QUBO of each instance (Q, Sigma, quotas, supplier ids)
figures/eda/              EDA figures (written by the notebooks)
figures/slides/           slide figures (written by the two scripts)
make_hamiltonian.py       QUBO JSON  ->  Ising h, J (.npz)
params.py                 QAOA run parameters (the only file to edit)
run.py                    QAOA run: optimise, sample, compare with brute force, save results/
qaoa_circuit.py           QAOA circuit (X or XY mixer) on Qiskit Aer
grafics.py                plots of a run  ->  results/plots/
test_circuit.py           checks: circuit vs NumPy, QAOA vs brute force, XY quota
hamiltonian_*.npz         Ising files of the small and medium instances (penalty / XY-mixer variants)
results/                  last QAOA run: result.json, circuit.qasm, state.npz, plots/
Dockerfile, run_qaoa.sh, qaoa.sub   container and HTCondor job for the QAOA run
slides/                   presentation (handout)
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# analysis (run from the repository root)
python analysis/generate_qubo.py          # qubo/*.json
python analysis/make_slide_figures.py     # figures/slides/ + L50 table
python analysis/make_pair_maps.py         # figures/slides/map_*, series_*
jupyter nbconvert --to notebook --execute --inplace analysis/eda.ipynb analysis/failures.ipynb   # figures/eda/

# QAOA
python make_hamiltonian.py qubo/qubo_cov_small.json penalty   # or "xy" for the XY mixer
#   -> qubo/hamiltonian_small_penalty.npz; set HAMILTONIAN and MIXER in params.py
python run.py                                                 # results/ and results/plots/
```

To run the QAOA in a container: `docker build -t qaoa-run .` then
`docker run --rm -v "$PWD/results:/app/results" qaoa-run` (see `qaoa.sub` for HTCondor).

## Data

Produção Agrícola Municipal (PAM), IBGE, SIDRA table 1612: planted area and production of beans, maize and cassava
for every microregion of Pernambuco and Paraíba, 1990–2024, as provided by the hackathon organisers.
Region outlines: IBGE meshes API.
