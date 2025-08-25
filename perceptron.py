import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit import transpile
from qiskit_aer import AerSimulator
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Data
gamma_train = [
[247, 8, 8, 247],
  [239, 16, 16, 239],
  [231, 24, 24, 231],
  [223, 33, 33, 223],
  [215, 41, 41, 215],
  [207, 49, 49, 207],
  [199, 57, 57, 199],
  [191, 65, 65, 191],
  [183, 73, 73, 183],
  [175, 81, 81, 175],
  [167, 89, 89, 167],
  [159, 98, 98, 159],
  [151, 106, 106, 151],
  [143, 114, 114, 143],
  [135, 122, 122, 135],
  [120, 135, 135, 120],
  [112, 143, 143, 112],
  [104, 151, 151, 104],
  [96, 159, 159, 96],
  [88, 167, 167, 88],
  [80, 175, 175, 80],
  [72, 183, 183, 72],
  [64, 191, 191, 64],
  [56, 199, 199, 56],
  [48, 207, 207, 48],
  [40, 215, 215, 40],
  [32, 223, 223, 32],
  [24, 231, 231, 24],
  [16, 239, 239, 16],
  [8, 247, 247, 8],
]


beta_phase = [np.pi/2, 0, 0, np.pi/2]

def intensity_to_phase(i):
    """Maps intensity i in [0,255] to phase phi in [0, pi/2]."""
    return (np.pi / 2.0) * (float(i) / 255.0)

def phase_to_intensity(phi):
    """Maps phase phi in [0, pi/2] to intensity i in [0, 255]."""
    return (phi / (np.pi / 2.0)) * 255.0

def gammas_to_phases(gamma_list):
    return np.array([[intensity_to_phase(i) for i in sample] for sample in gamma_list])

gamma_train_phases = gammas_to_phases(gamma_train)
beta_pixels = [phase_to_intensity(phi) for phi in beta_phase]  # Convert beta_phase to pixel intensities

# ---------------------- circuit builder ---------------------------------
def build_circuit_for_sample(gamma_phases, beta_phases):
    gamma = np.array(gamma_phases, dtype=float)
    beta = np.array(beta_phases, dtype=float)
    gamma_p = gamma - gamma[0]
    beta_p = beta - beta[0]

    q0 = QuantumRegister(1, 'q0')
    q1 = QuantumRegister(1, 'q1')
    anc = QuantumRegister(1, 'anc')
    c = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(q0, q1, anc, c)

    qc.h(q0[0])
    qc.h(q1[0])

    def controlled_phase(control_qubit, target_qubit, angle, control_is_one=True):
        if not control_is_one:
            qc.x(control_qubit)
        qc.cp(angle, control_qubit, target_qubit)
        if not control_is_one:
            qc.x(control_qubit)

    # gamma phases
    controlled_phase(q0[0], q1[0], gamma_p[1], control_is_one=False)
    qc.x(q1[0])
    controlled_phase(q0[0], q1[0], gamma_p[2], control_is_one=True)
    qc.x(q1[0])
    controlled_phase(q0[0], q1[0], gamma_p[3], control_is_one=True)

    # beta phases
    controlled_phase(q0[0], q1[0], -beta_p[1], control_is_one=False)
    qc.x(q1[0])
    controlled_phase(q0[0], q1[0], -beta_p[2], control_is_one=True)
    qc.x(q1[0])
    controlled_phase(q0[0], q1[0], -beta_p[3], control_is_one=True)

    qc.h(q0[0])
    qc.h(q1[0])
    qc.x(q0[0])
    qc.x(q1[0])
    qc.ccx(q0[0], q1[0], anc[0])
    qc.measure(anc[0], c[0])

    return qc

# ---------------------- simulation --------------------------------------
SIMULATOR = AerSimulator()

def p_ancilla_1_for_sample(gamma_phases, beta_phases, shots=4096):
    qc = build_circuit_for_sample(gamma_phases, beta_phases)
    tqc = transpile(qc, SIMULATOR)
    result = SIMULATOR.run(tqc, shots=shots).result()
    counts = result.get_counts()
    ones = counts.get('1', 0)
    total = sum(counts.values())
    return ones / total if total > 0 else 0.0

# ---------------------- SPSA-based evolution algorithm ---------------------------------
def spsa_evolve_to_target(initial_phases, target_phases, max_iters=200, threshold=0.01, a=0.1, c=0.2, alpha=0.602, gamma=0.101, shots=4096):
    theta = np.array(initial_phases, dtype=float)
    
    def cost(theta):
        p = p_ancilla_1_for_sample(theta, target_phases, shots=shots)
        return 1.0 - p
    
    # Check initial cost to skip optimization if already optimal
    current_cost = cost(theta)
    iters = 0
    if current_cost <= threshold:
        activation = np.exp(-iters / 50.0)
        return theta, current_cost, iters, activation
    
    # Early stopping setup
    prev_cost = current_cost
    min_improvement = 1e-4
    
    while current_cost > threshold and iters < max_iters:
        k = iters + 1
        a_k = a / (k ** alpha)
        c_k = c / (k ** gamma)
        
        # Generate perturbation vector
        delta = c_k * np.random.choice([-1.0, 1.0], size=len(theta))
        
        # Evaluate costs at perturbed points
        cost_plus = cost(theta + delta)
        cost_minus = cost(theta - delta)
        
        # Gradient approximation (element-wise)
        g = (cost_plus - cost_minus) / (2.0 * delta + 1e-10)  # Avoid division by zero
        
        # Update theta
        theta -= a_k * g
        
        # Evaluate new cost
        current_cost = cost(theta)
        
        # Early stopping if improvement is too small
        if abs(prev_cost - current_cost) < min_improvement and iters > 10:
            break
        
        prev_cost = current_cost
        iters += 1
    
    # Activation: higher if fewer iterations
    activation = np.exp(-iters / 50.0)
    
    return theta, current_cost, iters, activation

# Run the algorithm and collect results
activations = []
final_gammas = []
for i, initial_phases in enumerate(gamma_train_phases):
    final_theta, final_cost, iters, activation = spsa_evolve_to_target(initial_phases, beta_phase)
    # Convert final_theta (phases) back to pixel intensities
    final_gamma = [phase_to_intensity(theta) for theta in final_theta]
    print(f"Sample {i}: Iterations to converge: {iters}, Final cost: {final_cost:.4f}, Activation: {activation:.4f}")
    activations.append((i, activation))
    final_gammas.append(final_gamma)

# For pattern recognition: sort by activation descending
sorted_matches = sorted(activations, key=lambda x: x[1], reverse=True)

# Identify best and worst activation samples
best_idx = sorted_matches[0][0]  # Sample with highest activation
worst_idx = sorted_matches[-1][0]  # Sample with lowest activation

# Create a single plot with subplots
fig = plt.figure(figsize=(12, 8))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1])

# Best sample: Original, Evolved, Beta
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])
ax3 = fig.add_subplot(gs[0, 2])

# Original gamma (best sample)
original_best = np.array(gamma_train[best_idx]).reshape(2, 2)
ax1.imshow(original_best, cmap='gray', vmin=0, vmax=255)
ax1.set_title(f"Sample {best_idx} Original (Best)")
ax1.set_xticks([0, 1])
ax1.set_yticks([0, 1])
for (j, k) in [(0, 0), (0, 1), (1, 0), (1, 1)]:
    ax1.text(k, j, f"{int(original_best[j, k])}", ha='center', va='center', color='red')

# Evolved gamma (best sample)
evolved_best = np.array(final_gammas[best_idx]).reshape(2, 2)
ax2.imshow(evolved_best, cmap='gray', vmin=0, vmax=255)
ax2.set_title(f"Sample {best_idx} Evolved")
ax2.set_xticks([0, 1])
ax2.set_yticks([0, 1])
for (j, k) in [(0, 0), (0, 1), (1, 0), (1, 1)]:
    ax2.text(k, j, f"{int(evolved_best[j, k])}", ha='center', va='center', color='red')

# Beta (target)
beta = np.array(beta_pixels).reshape(2, 2)
ax3.imshow(beta, cmap='gray', vmin=0, vmax=255)
ax3.set_title("Target Beta")
ax3.set_xticks([0, 1])
ax3.set_yticks([0, 1])
for (j, k) in [(0, 0), (0, 1), (1, 0), (1, 1)]:
    ax3.text(k, j, f"{int(beta[j, k])}", ha='center', va='center', color='red')

# Worst sample: Original, Evolved, Beta
ax4 = fig.add_subplot(gs[1, 0])
ax5 = fig.add_subplot(gs[1, 1])
ax6 = fig.add_subplot(gs[1, 2])

# Original gamma (worst sample)
original_worst = np.array(gamma_train[worst_idx]).reshape(2, 2)
ax4.imshow(original_worst, cmap='gray', vmin=0, vmax=255)
ax4.set_title(f"Sample {worst_idx} Original (Worst)")
ax4.set_xticks([0, 1])
ax4.set_yticks([0, 1])
for (j, k) in [(0, 0), (0, 1), (1, 0), (1, 1)]:
    ax4.text(k, j, f"{int(original_worst[j, k])}", ha='center', va='center', color='red')

# Evolved gamma (worst sample)
evolved_worst = np.array(final_gammas[worst_idx]).reshape(2, 2)
ax5.imshow(evolved_worst, cmap='gray', vmin=0, vmax=255)
ax5.set_title(f"Sample {worst_idx} Evolved")
ax5.set_xticks([0, 1])
ax5.set_yticks([0, 1])
for (j, k) in [(0, 0), (0, 1), (1, 0), (1, 1)]:
    ax5.text(k, j, f"{int(evolved_worst[j, k])}", ha='center', va='center', color='red')

# Beta (target)
ax6.imshow(beta, cmap='gray', vmin=0, vmax=255)
ax6.set_title("Target Beta")
ax6.set_xticks([0, 1])
ax6.set_yticks([0, 1])
for (j, k) in [(0, 0), (0, 1), (1, 0), (1, 1)]:
    ax6.text(k, j, f"{int(beta[j, k])}", ha='center', va='center', color='red')

# Activation plot
ax7 = fig.add_subplot(gs[2, :])
indices = [x[0] for x in sorted_matches]
activs = [x[1] for x in sorted_matches]
bars = ax7.bar(indices, activs, color='gray')
ax7.set_xlabel("Sample Index")
ax7.set_ylabel("Activation")
ax7.set_title("Activation Values (Sorted by Matching Strength)")
ax7.set_xticks(indices)

# Highlight best and worst bars
bars[0].set_color('green')  # Best activation (first in sorted_matches)
bars[-1].set_color('red')   # Worst activation (last in sorted_matches)

# Add annotations to connect best and worst samples to activation bars
# Connection for best sample
ax1_pos = ax1.get_position()
ax7_pos = ax7.get_position()
fig.add_artist(patches.ConnectionPatch(
    xyA=(0.5, 0), coordsA=ax1.transAxes,  # Bottom center of best sample original
    xyB=(best_idx, sorted_matches[0][1]), coordsB=ax7.get_xaxis_transform(),
    arrowstyle='->', color='green', linewidth=1.5
))

# Connection for worst sample
ax4_pos = ax4.get_position()
fig.add_artist(patches.ConnectionPatch(
    xyA=(0.5, 0), coordsA=ax4.transAxes,  # Bottom center of worst sample original
    xyB=(worst_idx, sorted_matches[-1][1]), coordsB=ax7.get_xaxis_transform(),
    arrowstyle='->', color='red', linewidth=1.5
))

plt.tight_layout()
plt.savefig("combined_plot.png")
plt.close()

# Print pattern recognition results
print("\nPattern recognition results (sorted by matching strength):")
for idx, act in sorted_matches:
    print(f"Sample {idx}: Activation {act:.4f}")
