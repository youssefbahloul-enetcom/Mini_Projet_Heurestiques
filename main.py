"""
Programme principal du mini-projet PSAD :
  - Lit automatiquement les 25 instances listées dans all.txt
  - Exécute Q1, Q2, Q3, Q4 (GRASP), Q5 (Tabou) et Bonus IA (GRASP + Q-Learning)
  - Vérifie strictement que chaque solution respecte la capacité C
  - Chronomètre chaque approche et exporte les résultats dans Résultats.xlsx
"""

import random
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from export_excel import METHODES, exporter_resultats_excel
from heuristiques import (
    heuristique_constructive,
    heuristique_randomisee,
    recherche_locale,
)
from hybridation_ia import grasp_qlearning
from instance_loader import (
    lire_instance,
    lire_liste_instances,
    verifier_solution_stricte,
)
from metaheuristiques import grasp, recherche_tabou


def optimum_exact_pd(P: List[int], V: List[int], C: int) -> int:
    """
    Calcule l'optimum exact Z* par programmation dynamique vectorisée (O(n * C))
    uniquement comme référence pour évaluer le Gap (%) des heuristiques.
    """
    dp = np.zeros(C + 1, dtype=np.int64)
    for p, v in zip(P, V):
        if v == 0:
            dp += max(p, 0)
        elif v <= C:
            dp[v:] = np.maximum(dp[v:], dp[:-v] + p)
    return int(dp[C])


def executer_benchmark(dossier_travail: Path | None = None) -> List[Dict[str, Any]]:
    """Exécute toutes les approches sur l'ensemble des instances de all.txt."""
    if dossier_travail is None:
        dossier_travail = Path(__file__).resolve().parent

    instances = lire_liste_instances(dossier_travail / "all.txt")
    resultats: List[Dict[str, Any]] = []

    print(f"Exécution sur {len(instances)} instances...\n")

    for chemin_inst in instances:
        n, C, P, V = lire_instance(chemin_inst)
        opt_ref = optimum_exact_pd(P, V, C)

        # Q1 : Heuristique constructive (donne S0)
        t0 = time.perf_counter()
        S0, p1, v1 = heuristique_constructive(P, V, C)
        t_q1 = time.perf_counter() - t0
        verifier_solution_stricte(S0, P, V, C, "Q1_Glouton")

        # Q2 : Recherche locale à partir de S0
        t0 = time.perf_counter()
        sol2, p2, v2 = recherche_locale(S0, P, V, C, strategie="best")
        t_q2 = time.perf_counter() - t0
        verifier_solution_stricte(sol2, P, V, C, "Q2_RL")

        # Q3 : Heuristique constructive randomisée (alpha = 0.3)
        t0 = time.perf_counter()
        rng_q3 = random.Random(42)
        sol3, p3, v3 = heuristique_randomisee(P, V, C, alpha=0.3, rng=rng_q3)
        t_q3 = time.perf_counter() - t0
        verifier_solution_stricte(sol3, P, V, C, "Q3_Random")

        # Q4 : Métaheuristique GRASP (Q3 + Q2 sur 50 itérations)
        t0 = time.perf_counter()
        sol4, p4, v4 = grasp(
            P, V, C, nb_iter=50, alpha=0.3, strategie_rl="best", seed=42
        )
        t_q4 = time.perf_counter() - t0
        verifier_solution_stricte(sol4, P, V, C, "Q4_GRASP")

        # Q5 : Recherche Tabou simple à partir de S0
        t0 = time.perf_counter()
        sol5, p5, v5 = recherche_tabou(
            S0, P, V, C, max_iter=150, duree_tabou=10, max_sans_amelioration=60
        )
        t_q5 = time.perf_counter() - t0
        verifier_solution_stricte(sol5, P, V, C, "Q5_Tabou")

        # Bonus IA : GRASP + Q-Learning (choix adaptatif de alpha)
        t0 = time.perf_counter()
        sol_ia, p_ia, v_ia, _ = grasp_qlearning(
            P, V, C, nb_iter=60, strategie_rl="best", seed=42
        )
        t_ia = time.perf_counter() - t0
        verifier_solution_stricte(sol_ia, P, V, C, "Bonus_QL_GRASP")

        entree = {
            "instance": chemin_inst.name,
            "n": n,
            "C": C,
            "optimum_ref": opt_ref,
            "Q1_Glouton": {"valeur": p1, "volume": v1, "temps": t_q1},
            "Q2_RL": {"valeur": p2, "volume": v2, "temps": t_q2},
            "Q3_Random": {"valeur": p3, "volume": v3, "temps": t_q3},
            "Q4_GRASP": {"valeur": p4, "volume": v4, "temps": t_q4},
            "Q5_Tabou": {"valeur": p5, "volume": v5, "temps": t_q5},
            "Bonus_QL_GRASP": {"valeur": p_ia, "volume": v_ia, "temps": t_ia},
        }
        resultats.append(entree)

        print(
            f"{chemin_inst.name:18s} | Z*={opt_ref:4d} | "
            f"Q1={p1:4d} | Q2={p2:4d} | Q3={p3:4d} | "
            f"GRASP={p4:4d} | Tabou={p5:4d} | QL-GRASP={p_ia:4d}"
        )

    fichier_excel = exporter_resultats_excel(
        resultats, dossier_travail / "Résultats.xlsx"
    )
    print(f"\nExport terminé avec succès : {fichier_excel}")
    return resultats


if __name__ == "__main__":
    executer_benchmark()
