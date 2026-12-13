"""
Heuristiques classiques pour le problème du sac-à-dos 0/1 (PSAD) :
  - Question 1 : Heuristique constructive déterministe (glouton par densité p_j / v_j)
  - Question 2 : Recherche locale à partir de S0 (voisinage 1-flip + swap, Best-Improvement)
  - Question 3 : Heuristique constructive randomisée (RCL paramétrée par alpha)
"""

import random
from typing import List, Optional, Tuple


def heuristique_constructive(
    P: List[int], V: List[int], C: int
) -> Tuple[List[int], int, int]:
    """
    Q1 : Heuristique constructive gloutonne donnant une solution initiale S0.

    Critère glouton : tri par densité (ratio profit/volume) décroissante,
    avec départage par profit décroissant puis volume croissant.
    Complexité : O(n log n).
    """
    n = len(P)
    # Tri des indices selon le ratio p_j / v_j décroissant
    indices_tries = sorted(
        range(n),
        key=lambda j: (P[j] / V[j] if V[j] > 0 else float("inf"), P[j], -V[j]),
        reverse=True,
    )

    x = [0] * n
    profit_total = 0
    volume_total = 0

    for j in indices_tries:
        if volume_total + V[j] <= C:
            x[j] = 1
            profit_total += P[j]
            volume_total += V[j]

    return x, profit_total, volume_total


def recherche_locale(
    S0: List[int],
    P: List[int],
    V: List[int],
    C: int,
    strategie: str = "best",
) -> Tuple[List[int], int, int]:
    """
    Q2 : Recherche locale à partir d'une solution réalisable S0.

    Structure de voisinage N(s) :
      1. Mouvement 1-flip (ajout d'un objet j hors sac si V(s) + v_j <= C).
      2. Mouvement swap 1-pour-1 (retrait d'un objet i dans le sac et ajout
         d'un objet j hors sac tel que V(s) - v_i + v_j <= C).

    Stratégie d'exploration :
      - "best" (Descente la plus rapide / Best-Improvement) : explore tout le
        voisinage réalisable et choisit le meilleur voisin améliorant.
      - "first" (Amélioration itérative / First-Improvement) : adopte le premier
        voisin améliorant rencontré.

    Optimisation algorithmique : pour chaque capacité disponible w = C_rest + v_i,
    on précalcule en O(n + C) l'objet hors-sac j de profit maximal ayant v_j <= w,
    ce qui réduit l'exploration complète du voisinage swap à O(n + C) au lieu de O(n^2)
    tout en garantissant exactement le même résultat mathématique.
    """
    if strategie not in ("best", "first"):
        raise ValueError("strategie doit être 'best' ou 'first'.")

    n = len(P)
    x = S0.copy()
    profit = sum(P[j] * x[j] for j in range(n))
    volume = sum(V[j] * x[j] for j in range(n))

    if volume > C:
        raise ValueError(f"La solution initiale S0 viole la capacité : {volume} > {C}")

    while True:
        cap_restante = C - volume
        meilleur_delta = 0
        meilleur_mvt: Optional[Tuple[str, int, int]] = None  # ("add", -1, j) ou ("swap", i, j)

        # 1) Explorer les ajouts simples (1-flip 0 -> 1)
        for j in range(n):
            if x[j] == 0 and V[j] <= cap_restante:
                if P[j] > meilleur_delta:
                    meilleur_delta = P[j]
                    meilleur_mvt = ("add", -1, j)
                    if strategie == "first":
                        break

        if strategie == "first" and meilleur_mvt is not None:
            _, _, j_add = meilleur_mvt
            x[j_add] = 1
            profit += P[j_add]
            volume += V[j_add]
            continue

        # 2) Explorer les échanges 1-pour-1 (swap i in S, j not in S)
        if strategie == "best":
            # Précalcul : best_idx[w] = indice j hors sac avec v_j <= w maximisant P[j]
            # Borne max utile de capacité après retrait d'un objet i : <= C
            best_p = [-1] * (C + 1)
            best_j = [-1] * (C + 1)
            for j in range(n):
                if x[j] == 0 and V[j] <= C:
                    vj = V[j]
                    if P[j] > best_p[vj]:
                        best_p[vj] = P[j]
                        best_j[vj] = j

            # Passage en max préfixe sur les capacités 0..C
            for w in range(1, C + 1):
                if best_p[w - 1] > best_p[w]:
                    best_p[w] = best_p[w - 1]
                    best_j[w] = best_j[w - 1]

            for i in range(n):
                if x[i] == 1:
                    w_max = cap_restante + V[i]
                    if w_max > C:
                        w_max = C
                    j_cand = best_j[w_max]
                    if j_cand != -1:
                        delta = P[j_cand] - P[i]
                        if delta > meilleur_delta:
                            meilleur_delta = delta
                            meilleur_mvt = ("swap", i, j_cand)
        else:
            # First-improvement : balayage direct jusqu'au premier swap améliorant
            trouve = False
            for i in range(n):
                if x[i] == 1:
                    w_max = cap_restante + V[i]
                    for j in range(n):
                        if x[j] == 0 and V[j] <= w_max and P[j] > P[i]:
                            meilleur_delta = P[j] - P[i]
                            meilleur_mvt = ("swap", i, j)
                            trouve = True
                            break
                    if trouve:
                        break

        if meilleur_mvt is None or meilleur_delta <= 0:
            break

        # Appliquer le meilleur mouvement trouvé
        type_mvt, i_rem, j_add = meilleur_mvt
        if type_mvt == "add":
            x[j_add] = 1
            profit += P[j_add]
            volume += V[j_add]
        else:
            x[i_rem] = 0
            x[j_add] = 1
            profit += P[j_add] - P[i_rem]
            volume += V[j_add] - V[i_rem]

    return x, profit, volume


def heuristique_randomisee(
    P: List[int],
    V: List[int],
    C: int,
    alpha: float = 0.3,
    rng: Optional[random.Random] = None,
) -> Tuple[List[int], int, int]:
    """
    Q3 : Heuristique constructive randomisée (GRASP Phase 1).

    À chaque étape :
      - On filtre les objets non encore choisis qui tiennent dans la capacité restante.
      - On calcule leur densité d_j = p_j / v_j, puis d_min et d_max.
      - On construit la Restricted Candidate List (RCL) :
            RCL = { j | d_j >= d_max - alpha * (d_max - d_min) }
      - On tire un objet j* uniformément au hasard dans la RCL et on l'ajoute au sac.

    Paramètre alpha in [0, 1] :
      - alpha = 0 -> purement glouton
      - alpha = 1 -> purement aléatoire
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha doit être compris dans [0, 1].")

    if rng is None:
        rng = random.Random()

    n = len(P)
    densites = [P[j] / V[j] if V[j] > 0 else float("inf") for j in range(n)]

    x = [0] * n
    profit_total = 0
    volume_total = 0

    # Liste des candidats initiaux pouvant individuellement entrer dans le sac
    candidats = [j for j in range(n) if V[j] <= C]

    while candidats:
        cap_restante = C - volume_total
        # Filtrer les candidats encore admissibles
        candidats = [j for j in candidats if V[j] <= cap_restante]
        if not candidats:
            break

        d_max = max(densites[j] for j in candidats)
        d_min = min(densites[j] for j in candidats)
        if alpha == 1.0:
            seuil = d_min
        elif d_max == float("inf"):
            seuil = d_max
        else:
            seuil = d_max - alpha * (d_max - d_min)

        rcl = [j for j in candidats if densites[j] >= seuil - 1e-12]
        j_choisi = rng.choice(rcl)

        x[j_choisi] = 1
        profit_total += P[j_choisi]
        volume_total += V[j_choisi]
        candidats.remove(j_choisi)

    return x, profit_total, volume_total
