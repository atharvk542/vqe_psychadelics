import numpy as np
from qiskit.primitives import Estimator
from qiskit_algorithms import VQE, NumPyMinimumEigensolver
from qiskit_algorithms.optimizers import SLSQP
from qiskit_nature.second_q.algorithms import GroundStateEigensolver
from qiskit_nature.second_q.algorithms.initial_points import (
    HFInitialPoint,
    MP2InitialPoint,
)
from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.transformers import (
    ActiveSpaceTransformer,
    FreezeCoreTransformer,
)
from qiskit_nature.units import DistanceUnit

VQE_ANSATZ_NAME = "UCCSD"
VQE_MAPPER_NAME = "Jordan-Wigner"


def build_iteration_tracker():
    energy_history = []
    total_evaluations = 0
    current_run_last_eval = 0

    def capture_iteration(eval_count, params, value, metadata):
        nonlocal total_evaluations, current_run_last_eval
        del params, metadata

        if eval_count <= current_run_last_eval:
            total_evaluations += current_run_last_eval

        current_run_last_eval = eval_count
        energy_history.append((total_evaluations + eval_count, float(value)))

    def finalize_evaluations():
        return total_evaluations + current_run_last_eval

    return capture_iteration, energy_history, finalize_evaluations


def build_problem(
    atom_str: str,
    charge: int,
    spin: int,
    active_electrons: int,
    active_orbitals: int,
):
    driver = PySCFDriver(
        atom=atom_str,
        unit=DistanceUnit.ANGSTROM,
        basis="sto-3g",
        charge=charge,
        spin=spin,
    )
    problem = driver.run()

    freeze_core = FreezeCoreTransformer(freeze_core=True)
    problem = freeze_core.transform(problem)

    active_space = ActiveSpaceTransformer(
        num_electrons=active_electrons,
        num_spatial_orbitals=active_orbitals,
    )
    return active_space.transform(problem)


def solve_exact_ground_state(problem) -> dict:
    solver = GroundStateEigensolver(JordanWignerMapper(), NumPyMinimumEigensolver())
    result = solver.solve(problem)

    return {
        "total_energy": float(result.total_energies[0]),
        "electronic_energy": result.extracted_transformer_energies,
        "nuclear_repulsion": result.nuclear_repulsion_energy,
    }


def build_uccsd_initial_point(problem, ansatz) -> tuple[np.ndarray, str]:
    builders = (
        ("MP2", MP2InitialPoint()),
        ("HF", HFInitialPoint()),
    )

    for label, builder in builders:
        try:
            builder.compute(ansatz=ansatz, problem=problem)
            return builder.to_numpy_array(), label
        except Exception:
            continue

    return np.zeros(ansatz.num_parameters, dtype=float), "zero"


def run_uccsd_vqe(problem) -> dict:
    mapper = JordanWignerMapper()
    num_particles = problem.num_particles
    num_spatial_orbitals = problem.num_spatial_orbitals

    hf_state = HartreeFock(num_spatial_orbitals, num_particles, mapper)
    ansatz = UCCSD(
        num_spatial_orbitals,
        num_particles,
        mapper,
        initial_state=hf_state,
    )
    initial_point, initial_point_label = build_uccsd_initial_point(problem, ansatz)

    capture_iteration, energy_history, finalize_evaluations = build_iteration_tracker()
    vqe = VQE(
        Estimator(),
        ansatz,
        SLSQP(maxiter=250, ftol=1e-9),
        initial_point=initial_point,
        callback=capture_iteration,
    )
    solver = GroundStateEigensolver(mapper, vqe)
    result = solver.solve(problem)

    return {
        "ansatz": VQE_ANSATZ_NAME,
        "mapper": VQE_MAPPER_NAME,
        "total_energy": float(result.total_energies[0]),
        "electronic_energy": result.extracted_transformer_energies,
        "nuclear_repulsion": result.nuclear_repulsion_energy,
        "num_qubits": ansatz.num_qubits,
        "num_parameters": ansatz.num_parameters,
        "initial_point": initial_point_label,
        "optimizer": "SLSQP",
        "evaluations": finalize_evaluations() if energy_history else 0,
        "final_objective": energy_history[-1][1] if energy_history else None,
    }
