"""
Tests unitaires et de validation pour toutes les étapes du projet PSAD :
  - Lecture des instances
  - Q1, Q2, Q3, Q4 (GRASP), Q5 (Tabou) et Bonus IA (GRASP + Q-Learning)
  - Respect systématique de la capacité C
"""

import random
from pathlib import Path

from heuristiques import (
    heuristique_constructive,
    heuristique_randomisee,
    recherche_locale,
)
from hybridation_ia import grasp_qlearning
from instance_loader import (
    evaluer_solution,
    lire_instance,
    lire_liste_instances,
    verifier_solution_stricte,
)
from metaheuristiques import grasp, recherche_tabou


def tester_petit_exemple() -> None:
    """Teste toutes les méthodes sur un petit exemple vérifiable à la main."""
    # Exemple : n = 5 objets, C = 10
    # Objets : (p=10, v=5), (p=40, v=4), (p=30, v=6), (p=50, v=3), (p=35, v=7)
    # Densités : 2.0, 10.0, 5.0, 16.67, 5.0
    P = [10, 40, 30, 50, 35]
    V = [5, 4, 6, 3, 7]
    C = 10
    # Optimum exact : objets 1 (v=4, p=40) + 3 (v=3, p=50) -> v=7, p=90 ;
    # ou objets 3 (v=3, p=50) + 4 (v=7, p=35) -> v=10, p=85 ;
    # ou objets 1 (4, 40) + 2 (6, 30) -> 70 ;
    # ou objets 3 (3, 50) + 1 (4, 40) = 90 (v=7, reste 3). Max = 90.

    S0, p1, v1 = heuristique_constructive(P, V, C)
    verifier_solution_stricte(S0, P, V, C, "Q1_test")
    assert p1 == 90 and v1 == 7, f"Attendu p=90, v=7, obtenu p={p1}, v={v1}"

    sol2, p2, v2 = recherche_locale(S0, P, V, C)
    verifier_solution_stricte(sol2, P, V, C, "Q2_test")
    assert p2 >= p1

    sol3, p3, v3 = heuristique_randomisee(P, V, C, alpha=0.4, rng=random.Random(1))
    verifier_solution_stricte(sol3, P, V, C, "Q3_test")

    sol4, p4, v4 = grasp(P, V, C, nb_iter=20, alpha=0.4, seed=1)
    verifier_solution_stricte(sol4, P, V, C, "Q4_test")
    assert p4 == 90

    sol5, p5, v5 = recherche_tabou(S0, P, V, C, max_iter=30, duree_tabou=3)
    verifier_solution_stricte(sol5, P, V, C, "Q5_test")
    assert p5 == 90

    sol_ia, p_ia, v_ia, hist = grasp_qlearning(P, V, C, nb_iter=20, seed=1)
    verifier_solution_stricte(sol_ia, P, V, C, "IA_test")
    assert p_ia == 90 and sum(hist.values()) == 20
    print("[OK] Petit exemple validé pour Q1..Q5 + Bonus IA.")


def tester_instance_reelle() -> None:
    """Teste la lecture et l'exécution sur test100-SC(1).txt."""
    dossier = Path(__file__).resolve().parent
    instances = lire_liste_instances(dossier / "all.txt")
    assert len(instances) == 25, f"Attendu 25 instances, trouvé {len(instances)}"

    n, C, P, V = lire_instance(instances[0])
    assert n == 100 and C == 101

    S0, p1, _ = heuristique_constructive(P, V, C)
    _, v1, ok1 = evaluer_solution(S0, P, V, C)
    assert ok1 and v1 <= C

    sol2, p2, v2 = recherche_locale(S0, P, V, C)
    verifier_solution_stricte(sol2, P, V, C, "RL_reel")
    assert p2 >= p1

    sol4, p4, v4 = grasp(P, V, C, nb_iter=20, alpha=0.3, seed=42)
    verifier_solution_stricte(sol4, P, V, C, "GRASP_reel")

    sol5, p5, v5 = recherche_tabou(S0, P, V, C, max_iter=50, duree_tabou=8)
    verifier_solution_stricte(sol5, P, V, C, "Tabou_reel")

    sol_ia, p_ia, v_ia, _ = grasp_qlearning(P, V, C, nb_iter=25, seed=42)
    verifier_solution_stricte(sol_ia, P, V, C, "QL_GRASP_reel")

    print(
        f"[OK] Instance réelle {instances[0].name} validée : "
        f"Q1={p1}, Q2={p2}, GRASP={p4}, Tabou={p5}, QL-GRASP={p_ia}"
    )


if __name__ == "__main__":
    tester_petit_exemple()
    tester_instance_reelle()
