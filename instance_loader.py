"""
Module de lecture automatique des instances du problème du sac-à-dos 0/1 (PSAD)
et de vérification de l'admissibilité des solutions par rapport à la capacité C.
"""

from pathlib import Path
from typing import List, Tuple


def lire_liste_instances(chemin_liste: str | Path) -> List[Path]:
    """
    Lit le fichier sommaire (ex: all.txt) contenant le nombre d'instances
    sur la première ligne puis les noms de fichiers, et retourne leurs chemins.
    """
    chemin_liste = Path(chemin_liste)
    dossier = chemin_liste.parent

    with chemin_liste.open("r", encoding="utf-8") as f:
        premiere_ligne = f.readline().strip()
        if not premiere_ligne:
            raise ValueError(f"Fichier liste vide : {chemin_liste}")
        nb_inst = int(premiere_ligne)

        instances: List[Path] = []
        for _ in range(nb_inst):
            ligne = f.readline()
            if not ligne:
                break
            nom = ligne.strip()
            if nom:
                instances.append(dossier / nom)

    return instances


def lire_instance(chemin_fichier: str | Path) -> Tuple[int, int, List[int], List[int]]:
    """
    Lit un fichier d'instance PSAD au format :
      Ligne 1 : n (nombre d'objets)
      Ligne 2 : C (capacité du sac)
      Lignes suivantes : p_j  v_j (profit et volume de chaque objet)

    Retourne : (n, C, P, V)
    """
    chemin_fichier = Path(chemin_fichier)
    with chemin_fichier.open("r", encoding="utf-8") as f:
        n = int(f.readline().strip())
        C = int(f.readline().strip())
        P: List[int] = []
        V: List[int] = []

        for idx in range(n):
            ligne = f.readline().strip()
            if not ligne:
                raise ValueError(
                    f"Ligne manquante pour l'objet {idx} dans {chemin_fichier}"
                )
            p_str, v_str = ligne.split()
            P.append(int(p_str))
            V.append(int(v_str))

    return n, C, P, V


def evaluer_solution(
    x: List[int], P: List[int], V: List[int], C: int
) -> Tuple[int, int, bool]:
    """
    Calcule le profit total, le volume total et vérifie la réalisabilité
    d'une solution binaire x (x_j in {0, 1} et sum(V[j] * x[j]) <= C).
    """
    if len(x) != len(P) or len(P) != len(V):
        raise ValueError("Les tailles de x, P et V doivent être identiques.")

    binaire_ok = all(xi in (0, 1) for xi in x)
    profit = sum(p * xi for p, xi in zip(P, x))
    volume = sum(v * xi for v, xi in zip(V, x))
    est_realisable = binaire_ok and (volume <= C)

    return profit, volume, est_realisable


def verifier_solution_stricte(
    x: List[int], P: List[int], V: List[int], C: int, nom_methode: str = ""
) -> Tuple[int, int]:
    """
    Vérifie qu'une solution respecte la contrainte binaire et la capacité C.
    Lève une AssertionError si la solution est invalide.
    """
    profit, volume, est_realisable = evaluer_solution(x, P, V, C)
    if not est_realisable:
        raise AssertionError(
            f"[{nom_methode}] Solution invalide : volume={volume} > C={C} ou valeurs non binaires."
        )
    return profit, volume
