import warnings

import pubchempy as pcp
from pyscf import cc, gto, mp, scf
from rdkit import Chem
from rdkit.Chem import AllChem

from plotting import plot_results
from vqe_solver import (
    VQE_ANSATZ_NAME,
    VQE_MAPPER_NAME,
    build_problem,
    run_uccsd_vqe,
    solve_exact_ground_state,
)

warnings.filterwarnings("ignore")

RUN_VQE = True

MOLECULES = {
    "indole": {
        "pubchem_name": "indole",
        "charge": 0,
        "spin": 0,
        "active_electrons": 4,
        "active_orbitals": 4,
        "active_space_candidates": [(4, 4), (6, 6)],
    },
    "tryptamine": {
        "pubchem_name": "tryptamine",
        "charge": 0,
        "spin": 0,
        "active_electrons": 4,
        "active_orbitals": 4,
        "active_space_candidates": [(4, 4), (6, 6)],
    },
    "dmt": {
        "pubchem_name": "N,N-Dimethyltryptamine",
        "charge": 0,
        "spin": 0,
        "active_electrons": 4,
        "active_orbitals": 4,
        "active_space_candidates": [(4, 4), (6, 6)],
    },
    "psilocin": {
        "pubchem_name": "psilocin",
        "charge": 0,
        "spin": 0,
        "active_electrons": 4,
        "active_orbitals": 4,
        "active_space_candidates": [(4, 4), (6, 6)],
    },
    "psilocybin": {
        "pubchem_name": "psilocybin",
        "charge": 0,
        "spin": 0,
        "active_electrons": 4,
        "active_orbitals": 4,
        "active_space_candidates": [(4, 4), (6, 6)],
    },
}

ACTIVE_SPACE_CONVERGENCE_THRESHOLD_MHA = 2.0


def fetch_geometry(pubchem_name: str) -> str:
    compounds = pcp.get_compounds(pubchem_name, "name")
    if not compounds:
        raise ValueError(f"Could not find '{pubchem_name}' on PubChem.")

    cid = compounds[0].cid
    props = pcp.get_properties(["IsomericSMILES", "CanonicalSMILES"], cid, "cid")
    if not props:
        raise ValueError(f"Could not retrieve properties for '{pubchem_name}'.")

    smiles = props[0].get("SMILES") or props[0].get("ConnectivitySMILES")
    if not smiles:
        raise ValueError(
            f"No SMILES found for '{pubchem_name}'. Props returned: {props[0]}"
        )

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES for '{pubchem_name}': {smiles}")
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    AllChem.EmbedMolecule(mol, params)
    AllChem.MMFFOptimizeMolecule(mol)

    conf = mol.GetConformer()
    parts = []
    for index, atom in enumerate(mol.GetAtoms()):
        position = conf.GetAtomPosition(index)
        parts.append(
            f"{atom.GetSymbol()} {position.x:.6f} {position.y:.6f} {position.z:.6f}"
        )

    return "; ".join(parts)


def run_classical_baselines(atom_str: str, charge: int, spin: int) -> dict:
    atom_pyscf = [line.split() for line in atom_str.replace(";", "\n").splitlines()]
    atom_pyscf = [
        [atom[0], (float(atom[1]), float(atom[2]), float(atom[3]))]
        for atom in atom_pyscf
    ]

    mol = gto.Mole()
    mol.atom = atom_pyscf
    mol.basis = "sto-3g"
    mol.charge = charge
    mol.spin = spin
    mol.verbose = 0
    mol.build()

    hf = scf.RHF(mol)
    hf_energy = hf.kernel()

    mp2_solver = mp.MP2(hf)
    mp2_energy = mp2_solver.kernel()[0] + hf_energy

    ccsd_solver = cc.CCSD(hf)
    ccsd_solver.kernel()
    ccsd_energy = ccsd_solver.e_tot

    try:
        ccsd_t_energy = ccsd_energy + ccsd_solver.ccsd_t()
    except Exception:
        ccsd_t_energy = None

    return {
        "HF": hf_energy,
        "MP2": mp2_energy,
        "CCSD": ccsd_energy,
        "CCSD(T)": ccsd_t_energy,
    }


def enrich_energy_metrics(
    result: dict, exact_energy: float, full_reference: float | None
) -> dict:
    enriched = dict(result)
    enriched["ansatz_error_mha"] = (enriched["total_energy"] - exact_energy) * 1000
    enriched["total_error_vs_ccsdt_mha"] = None
    if full_reference is not None:
        enriched["total_error_vs_ccsdt_mha"] = (
            enriched["total_energy"] - full_reference
        ) * 1000
    return enriched


def select_active_space(atom_str: str, config: dict, baselines: dict) -> tuple:
    candidates = config.get(
        "active_space_candidates",
        [(config["active_electrons"], config["active_orbitals"])],
    )

    scan = []
    problems = []
    selected_index = len(candidates) - 1
    previous_exact_energy = None

    for index, (active_electrons, active_orbitals) in enumerate(candidates):
        problem = build_problem(
            atom_str,
            config["charge"],
            config["spin"],
            active_electrons,
            active_orbitals,
        )
        exact_result = solve_exact_ground_state(problem)

        delta_prev_mha = None
        if previous_exact_energy is not None:
            delta_prev_mha = (
                abs(exact_result["total_energy"] - previous_exact_energy) * 1000
            )

        truncation_error_mha = None
        if baselines["CCSD(T)"] is not None:
            truncation_error_mha = (
                exact_result["total_energy"] - baselines["CCSD(T)"]
            ) * 1000

        scan.append(
            {
                "num_electrons": active_electrons,
                "num_orbitals": active_orbitals,
                "exact_total_energy": exact_result["total_energy"],
                "delta_prev_mha": delta_prev_mha,
                "truncation_error_vs_ccsdt_mha": truncation_error_mha,
            }
        )
        problems.append(problem)

        if (
            delta_prev_mha is not None
            and delta_prev_mha <= ACTIVE_SPACE_CONVERGENCE_THRESHOLD_MHA
        ):
            selected_index = index - 1
            break

        previous_exact_energy = exact_result["total_energy"]

    selected_summary = dict(scan[selected_index])
    selected_summary["selection_reason"] = (
        "converged_against_larger_space"
        if selected_index < len(scan) - 1
        else "largest_tested_space"
    )
    return problems[selected_index], scan, selected_summary


def run_data_workflow() -> dict:
    all_results = {}

    for mol_key, config in MOLECULES.items():
        print(f"\n{'=' * 60}")
        print(f"  Molecule: {mol_key.upper()}")
        print(f"{'=' * 60}")

        atom_str = fetch_geometry(config["pubchem_name"])
        num_atoms = len(atom_str.split(";"))
        print(f"  Geometry fetched from PubChem ({num_atoms} atoms)")

        print("\n  Running classical baselines (PySCF)...")
        baselines = run_classical_baselines(atom_str, config["charge"], config["spin"])
        for method, energy in baselines.items():
            if energy is not None:
                print(f"    {method:<10}: {energy:.8f} Ha")

        problem, active_space_scan, selected_active_space = select_active_space(
            atom_str,
            config,
            baselines,
        )

        print("\n  Active-space scan (exact reduced-Hamiltonian reference)...")
        for candidate in active_space_scan:
            label = f"({candidate['num_electrons']}e, {candidate['num_orbitals']}o)"
            print(f"    {label:<12}: {candidate['exact_total_energy']:.8f} Ha")
            if candidate["delta_prev_mha"] is not None:
                print(
                    f"      Delta vs smaller space : {candidate['delta_prev_mha']:.3f} mHa"
                )
            if candidate["truncation_error_vs_ccsdt_mha"] is not None:
                print(
                    "      Truncation vs CCSD(T): "
                    f"{candidate['truncation_error_vs_ccsdt_mha']:.3f} mHa"
                )

        print(
            "\n  Selected active space: "
            f"({selected_active_space['num_electrons']}e, "
            f"{selected_active_space['num_orbitals']}o) "
            f"[{selected_active_space['selection_reason']}]"
        )

        exact_reference = {
            "total_energy": selected_active_space["exact_total_energy"],
            "truncation_error_vs_ccsdt_mha": selected_active_space[
                "truncation_error_vs_ccsdt_mha"
            ],
        }

        molecule_results = {
            "baselines": baselines,
            "active_space_scan": active_space_scan,
            "selected_active_space": selected_active_space,
            "exact_reference": exact_reference,
        }

        if RUN_VQE:
            print(f"\n  Running VQE with {VQE_ANSATZ_NAME} on {VQE_MAPPER_NAME}...")
            vqe_result = run_uccsd_vqe(problem)
            vqe_result = enrich_energy_metrics(
                vqe_result,
                exact_reference["total_energy"],
                baselines["CCSD(T)"],
            )
            print(f"    Total energy : {vqe_result['total_energy']:.8f} Ha")
            print(f"    Ansatz error : {vqe_result['ansatz_error_mha']:.3f} mHa")
            print(f"    Parameters   : {vqe_result['num_parameters']}")
            print(f"    Qubits       : {vqe_result['num_qubits']}")
            print(f"    Initial point: {vqe_result['initial_point']}")
            if vqe_result["total_error_vs_ccsdt_mha"] is not None:
                print(
                    "    Total vs CCSD(T): "
                    f"{vqe_result['total_error_vs_ccsdt_mha']:.3f} mHa"
                )
            molecule_results["vqe"] = vqe_result

        all_results[mol_key] = molecule_results

    return all_results


def print_summary(all_results: dict):
    print(f"\n\n{'=' * 60}")
    print("  SUMMARY")
    print(f"{'=' * 60}")
    for mol_key, results in all_results.items():
        print(f"\n  {mol_key.upper()}")
        print(f"  {'Method':<30} {'Energy (Ha)'}")
        print(f"  {'-' * 30} {'-' * 15}")
        for method, energy in results["baselines"].items():
            if energy is not None:
                print(f"  {method:<30} {energy:.8f}")

        exact_label = (
            "Exact active space "
            f"({results['selected_active_space']['num_electrons']}e, "
            f"{results['selected_active_space']['num_orbitals']}o)"
        )
        print(f"  {exact_label:<30} {results['exact_reference']['total_energy']:.8f}")

        if "vqe" in results:
            vqe_label = f"{results['vqe']['ansatz']} [{results['vqe']['mapper']}]"
            print(f"  {vqe_label:<30} {results['vqe']['total_energy']:.8f}")


def main():
    all_results = run_data_workflow()
    print_summary(all_results)

    if RUN_VQE:
        print("\n\n  Generating plots...")
        plot_results(all_results)
    else:
        print("\n\n  Skipping VQE plots because RUN_VQE is False.")

    return all_results


if __name__ == "__main__":
    main()
