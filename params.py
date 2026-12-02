"""
RUN PARAMETERS. Edit only this file; run.py reads it.
"""

# ---------------------------------------------------------------- 1. Hamiltonian
# "test"        -> random instance, to rehearse the whole workflow.
# "path.npz"    -> file from the team with two arrays:
#                    h : vector of n numbers             (local fields)
#                    J : n x n UPPER-TRIANGULAR matrix with zero diagonal (each pair once)
#                  Create it with:  np.savez("hamiltonian.npz", h=h, J=J)
HAMILTONIAN = "hamiltonian_small_penalty.npz"   # medium: 26 suppliers (10 beans, 4 maize, 12 cassava)
N_TEST = 8              # number of qubits of the test instance
TEST_SEED = 1           # seed of the test instance

# ---------------------------------------------------------------- 2. Mixer
# "X"  -> standard mixer. Use it if the quota is a penalty inside H (or there is no quota).
# "XY" -> XY mixer. The quota is a hard constraint: the state never leaves the valid portfolios.
MIXER = "X"

# Only used when MIXER = "XY":
GROUPS = [list(range(0, 10)), list(range(10, 14)), list(range(14, 26))]   # beans, maize, cassava qubits (suppliers) of each crop; they partition 0..n-1 without repeats
QUOTAS = [2, 2, 3]                      # how many suppliers to select in each group

# ---------------------------------------------------------------- 3. QAOA
LAYERS = 3        # p: number of layers (2p parameters: p gammas and p betas)
RESTARTS = 3       # random starting points of the optimizer; the best one is kept
MAXITER = 200      # maximum COBYLA iterations in each optimization
SEED = 0           # seed of the initial angles (same seed = same result)

# ---------------------------------------------------------------- 3b. Simulator (Qiskit Aer + Sampler)
# Every evaluation runs the circuit on the Aer simulator with SHOTS measurements, as a real device would.
# <H> is therefore estimated from samples (noisy; COBYLA copes) and the answer is the lowest-energy bitstring sampled.
SHOTS = 4096
AER_METHOD = "matrix_product_state"      # Aer method: "statevector" (up to ~28 qubits) | "automatic" | "matrix_product_state"
                                # (MPS only pays off for little entanglement; a dense Ising does not qualify)

# ---------------------------------------------------------------- 4. Checks and outputs
VERIFY = True                   # runs test_circuit.py (circuit vs NumPy, QAOA vs brute force, XY quota)
BRUTE_FORCE_MAX_QUBITS = 20     # if n <= this, compare against the exact ground state (2^n states)
BASIS_GATES = ["rz", "rx", "ry", "cx", "x", "h", "sx"]   # basis used to count depth and CNOTs
OUTPUT_DIR = "results"
SAVE_STATE = True               # saves results/state.npz: probability of every basis state and its energy
                                # (index s <-> bitstring with qubit i = bit i of s)

# ---------------------------------------------------------------- 5. Plots (grafics.py)
PLOTS = True                    # run.py calls grafics.py at the end; ALL images go to one folder
PLOTS_DIR = "plots"             # subfolder of OUTPUT_DIR  ->  results/plots/
PLOT_DPI = 150
PLOT_SCALING = True             # resources and simulation time vs number of qubits (dense Ising, X mixer)
SCALING_QUBITS = [4, 6, 8, 10, 12, 14, 16, 18]
