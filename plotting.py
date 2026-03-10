import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

METHOD_COLORS = {
    "HF": "#4C72B0",
    "MP2": "#55A868",
    "CCSD": "#C44E52",
    "CCSD(T)": "#222222",
    "Exact active space": "#3B3B3B",
    "UCCSD VQE": "#8172B2",
}


def plot_results(all_results: dict):
    molecules = list(all_results.keys())
    n_mols = len(molecules)

    fig, axes = plt.subplots(1, n_mols, figsize=(6 * n_mols, 5), sharey=False)
    if n_mols == 1:
        axes = [axes]

    for ax, mol_key in zip(axes, molecules):
        results = all_results[mol_key]
        reference = results["baselines"]["CCSD(T)"]
        if reference is None:
            ax.set_title(f"{mol_key.capitalize()}\n(no CCSD(T) ref)", fontsize=12)
            continue

        labels = []
        energies = []
        for method in ("HF", "MP2", "CCSD"):
            value = results["baselines"].get(method)
            if value is not None:
                labels.append(method)
                energies.append(value)

        labels.append("Exact active space")
        energies.append(results["selected_active_space"]["exact_total_energy"])

        vqe_label = f"{results['vqe']['ansatz']} VQE"
        labels.append(vqe_label)
        energies.append(results["vqe"]["total_energy"])

        errors = [(energy - reference) * 1000 for energy in energies]
        colors = [METHOD_COLORS.get(label, "#999999") for label in labels]
        display_labels = [label.replace(" ", "\n") for label in labels]

        ax.bar(display_labels, errors, color=colors, edgecolor="black", linewidth=0.6)
        ax.axhline(
            0,
            color="black",
            linewidth=0.9,
            linestyle="--",
            label="CCSD(T) reference",
        )
        ax.axhline(
            1.6,
            color="red",
            linewidth=0.9,
            linestyle=":",
            label="Chemical accuracy (+/-1.6 mHa)",
        )
        ax.axhline(-1.6, color="red", linewidth=0.9, linestyle=":")
        ax.set_title(mol_key.capitalize(), fontsize=13, fontweight="bold")
        ax.set_ylabel("Total energy error vs CCSD(T) (mHa)", fontsize=10)
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
        ax.tick_params(axis="x", labelsize=8)
        ax.legend(fontsize=7, loc="upper right")

    fig.suptitle("Total Error vs CCSD(T) Reference", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("energy_errors.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: energy_errors.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(n_mols)
    vqe_errors = [
        all_results[mol_key]["vqe"]["ansatz_error_mha"] for mol_key in molecules
    ]

    ax.bar(
        x,
        vqe_errors,
        width=0.45,
        color=METHOD_COLORS["UCCSD VQE"],
        edgecolor="black",
        linewidth=0.6,
        label="UCCSD VQE",
    )
    ax.axhline(
        0,
        color="black",
        linewidth=0.9,
        linestyle="--",
        label="Exact active-space reference",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([molecule.capitalize() for molecule in molecules], fontsize=11)
    ax.set_ylabel("VQE error vs exact active space (mHa)", fontsize=10)
    ax.set_title(
        "UCCSD Error Inside the Selected Active Space", fontsize=13, fontweight="bold"
    )
    ax.legend(fontsize=8)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    plt.tight_layout()
    plt.savefig("active_space_errors.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: active_space_errors.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    parameter_counts = [
        all_results[mol_key]["vqe"]["num_parameters"] for mol_key in molecules
    ]
    qubit_counts = [all_results[mol_key]["vqe"]["num_qubits"] for mol_key in molecules]
    labels = [molecule.capitalize() for molecule in molecules]

    ax1.bar(
        x,
        parameter_counts,
        width=0.45,
        color=METHOD_COLORS["UCCSD VQE"],
        edgecolor="black",
        linewidth=0.6,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_ylabel("Number of parameters", fontsize=10)
    ax1.set_title("UCCSD Parameter Count", fontsize=11, fontweight="bold")
    ax1.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    ax2.bar(
        x,
        qubit_counts,
        width=0.45,
        color="#5A7FB8",
        edgecolor="black",
        linewidth=0.6,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=10)
    ax2.set_ylabel("Qubit count", fontsize=10)
    ax2.set_title("Jordan-Wigner Qubit Count", fontsize=11, fontweight="bold")
    ax2.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    plt.tight_layout()
    plt.savefig("circuit_complexity.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: circuit_complexity.png")
