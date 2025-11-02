# ================================================
# Quantum Fourier Transform Implementation in Qiskit
# ================================================
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram
from qiskit.circuit.library import QFT
import numpy as np
import matplotlib.pyplot as plt


# ------------------------------------------------
# 1. Custom QFT implementation
# ------------------------------------------------
def qft_circuit(n):
    """
    Create an n-qubit Quantum Fourier Transform circuit.
    Args:
        n (int): Number of qubits
    Returns:
        QuantumCircuit: QFT circuit on n qubits
    """
    qc = QuantumCircuit(n)
    for j in range(n):
        qc.h(j)
        for k in range(j + 1, n):
            angle = np.pi / (2 ** (k - j))
            qc.cp(angle, k, j)
    for i in range(n // 2):
        qc.swap(i, n - i - 1)
    qc.name = "QFT"
    return qc


# ------------------------------------------------
# 2. Inverse QFT implementation
# ------------------------------------------------
def inverse_qft_circuit(n):
    """Inverse Quantum Fourier Transform (IQFT)."""
    qc = qft_circuit(n).inverse()
    qc.name = "QFT†"
    return qc


# ------------------------------------------------
# 3. Apply QFT on a computational basis state
# ------------------------------------------------
def apply_qft_on_state(n, state_decimal):
    """
    Prepare a computational basis state |state_decimal⟩
    and apply QFT to it.
    """
    qc = QuantumCircuit(n)
    binary_str = format(state_decimal, f"0{n}b")
    for i, bit in enumerate(reversed(binary_str)):
        if bit == "1":
            qc.x(i)

    qc.barrier()
    qc.append(qft_circuit(n), range(n))
    qc.barrier()
    qc.measure_all()

    backend = AerSimulator()
    qc = transpile(qc, backend)
    result = backend.run(qc, shots=2048).result()
    counts = result.get_counts()

    print(f"\nInput basis state: |{state_decimal}⟩ ({binary_str})")
    return qc, counts


# ------------------------------------------------
# 4. Compare with Qiskit’s built-in QFT
# ------------------------------------------------
def compare_qft(n):
    custom_qft = qft_circuit(n)
    built_in_qft = QFT(num_qubits=n, do_swaps=True).decompose()
    print("\nCustom QFT Circuit:")
    print(custom_qft.draw("text"))
    print("\nQiskit Built-in QFT Circuit:")
    print(built_in_qft.draw("text"))


# ------------------------------------------------
# 5. Run and visualize
# ------------------------------------------------
if __name__ == "__main__":
    n_qubits = 3
    qc, counts = apply_qft_on_state(n_qubits, state_decimal=3)
    plot_histogram(counts)
    plt.title("Output distribution after QFT on |3⟩")
    plt.show()

    compare_qft(n_qubits)

    inv_qft = inverse_qft_circuit(n_qubits)
    print("\nInverse QFT Circuit:")
    print(inv_qft.draw("text"))