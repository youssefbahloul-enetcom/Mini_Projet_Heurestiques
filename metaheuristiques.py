"""
Métaheuristiques pour le problème du sac-à-dos 0/1 (PSAD) :
  - Question 4 : GRASP (Greedy Randomized Adaptive Search Procedure)
  - Question 5 : Recherche Tabou simple avec liste tabou à durée fixe et critère d'aspiration
"""

import random
from typing import List, Optional, Tuple

from heuristiques import heuristique_randomisee, recherche_locale


def grasp(
    P: List[int],
    V: List[int],
    C: int,
    nb_iter: int = 50,
    alpha: float = 0.3,
    strategie_rl: str = "best",
    seed: Optional[int] = 42,
) -> Tuple[List[int], int, int]:
    """
    Q4 : Métaheuristique GRASP (Greedy Randomized Adaptive Search Procedure).

    À chaque itération (multi-départ indépendant) :
      1. Phase constructive : construction d'une solution s via heuristique_randomisee (Q3).
      2. Phase d'amélioration : recherche_locale (Q2) à partir de s -> s'.
      3. Mémorisation de la meilleure solution globale s*.

    Critère d'arrêt : nombre fixé d'itérations (nb_iter).
    """
    if nb_iter <= 0:
        raise ValueError("nb_iter doit être strictement positif.")

    rng = random.Random(seed)
    n = len(P)
    meilleure_sol = [0] * n
    meilleur_profit = -1
    meilleur_volume = 0

    for _ in range(nb_iter):
        # 1. Construction gloutonne randomisée (Q3)
        s, _, _ = heuristique_randomisee(P, V, C, alpha=alpha, rng=rng)
        # 2. Recherche locale (Q2)
        s_amelioree, profit_loc, volume_loc = recherche_locale(
            s, P, V, C, strategie=strategie_rl
        )

        # 3. Mise à jour du record global
        if profit_loc > meilleur_profit:
            meilleur_profit = profit_loc
            meilleur_volume = volume_loc
            meilleure_sol = s_amelioree

    return meilleure_sol, meilleur_profit, meilleur_volume


def recherche_tabou(
    S0: List[int],
    P: List[int],
    V: List[int],
    C: int,
    max_iter: int = 150,
    duree_tabou: int = 10,
    max_sans_amelioration: int = 60,
) -> Tuple[List[int], int, int]:
    """
    Q5 : Métaheuristique Recherche Tabou simple pour le PSAD.

    Voisinage N(s) :
      - Ajout 1-flip (0 -> 1) d'un objet j si V(s) + v_j <= C
      - Retrait 1-flip (1 -> 0) d'un objet i dans s (permet de quitter un optimum local)
      - Échange 1-pour-1 (swap i in s, j not in s) si V(s) - v_i + v_j <= C

    Liste tabou :
      - Liste tabou basée sur les attributs (mouvements inverses) de durée fixe
        `duree_tabou` itérations : lorsqu'un objet change d'état (ajouté ou retiré),
        il lui est interdit de changer de nouveau d'état pendant `duree_tabou` itérations
        (équivalent à une file circulaire de longueur fixe).

    Critère d'aspiration :
      - Un mouvement tabou est autorisé s'il produit une solution réalisable
        strictement meilleure que la meilleure solution globale connue s*.

    Critères d'arrêt :
      - Nombre maximal d'itérations `max_iter`, OU
      - `max_sans_amelioration` itérations consécutives sans améliorer s*.
    """
    n = len(P)
    x = S0.copy()
    profit = sum(P[j] * x[j] for j in range(n))
    volume = sum(V[j] * x[j] for j in range(n))

    if volume > C:
        raise ValueError(f"La solution initiale S0 viole la capacité : {volume} > {C}")

    meilleure_sol = x.copy()
    meilleur_profit = profit
    meilleur_volume = volume

    # tabu_until[j] = itération à partir de laquelle l'objet j n'est plus tabou
    tabu_until = [0] * n
    sans_amelioration = 0

    for it in range(1, max_iter + 1):
        cap_restante = C - volume

        # Meilleur mouvement admissible (non tabou ou vérifiant l'aspiration)
        best_delta = -float("inf")
        best_mvt: Optional[Tuple[str, int, int]] = None

        # --- Précalcul O(n + C) pour les swaps ---
        # 1) Meilleur objet hors sac NON tabou pour chaque capacité <= w
        nt_p = [-1] * (C + 1)
        nt_j = [-1] * (C + 1)
        # 2) Meilleur objet hors sac (tous confondus, pour tester l'aspiration)
        all_p = [-1] * (C + 1)
        all_j = [-1] * (C + 1)

        for j in range(n):
            if x[j] == 0 and V[j] <= C:
                vj = V[j]
                pj = P[j]
                if pj > all_p[vj]:
                    all_p[vj] = pj
                    all_j[vj] = j
                if tabu_until[j] <= it and pj > nt_p[vj]:
                    nt_p[vj] = pj
                    nt_j[vj] = j

        for w in range(1, C + 1):
            if nt_p[w - 1] > nt_p[w]:
                nt_p[w] = nt_p[w - 1]
                nt_j[w] = nt_j[w - 1]
            if all_p[w - 1] > all_p[w]:
                all_p[w] = all_p[w - 1]
                all_j[w] = all_j[w - 1]

        # --- Évaluation des 1-flip (ajouts et retraits) ---
        for j in range(n):
            est_tabou = tabu_until[j] > it
            if x[j] == 0:
                if V[j] <= cap_restante:
                    delta = P[j]
                    aspiration = (profit + delta) > meilleur_profit
                    if (not est_tabou or aspiration) and delta > best_delta:
                        best_delta = delta
                        best_mvt = ("add", -1, j)
            else:
                delta = -P[j]
                aspiration = (profit + delta) > meilleur_profit
                if (not est_tabou or aspiration) and delta > best_delta:
                    best_delta = delta
                    best_mvt = ("rem", j, -1)

        # --- Évaluation des swaps 1-pour-1 ---
        for i in range(n):
            if x[i] == 1:
                w_max = cap_restante + V[i]
                if w_max > C:
                    w_max = C

                # Cas 1 : swap non tabou (ni i ni j ne sont tabous)
                if tabu_until[i] <= it:
                    j_nt = nt_j[w_max]
                    if j_nt != -1:
                        delta = P[j_nt] - P[i]
                        if delta > best_delta:
                            best_delta = delta
                            best_mvt = ("swap", i, j_nt)

                # Cas 2 : aspiration (même si i ou j est tabou, si on bat le record)
                j_all = all_j[w_max]
                if j_all != -1:
                    delta_all = P[j_all] - P[i]
                    if (profit + delta_all) > meilleur_profit and delta_all > best_delta:
                        best_delta = delta_all
                        best_mvt = ("swap", i, j_all)

        if best_mvt is None:
            # Aucun mouvement admissible disponible
            break

        # Appliquer le meilleur mouvement admissible et mettre à jour la liste tabou
        type_mvt, i_rem, j_add = best_mvt
        if type_mvt == "add":
            x[j_add] = 1
            profit += P[j_add]
            volume += V[j_add]
            tabu_until[j_add] = it + duree_tabou + 1
        elif type_mvt == "rem":
            x[i_rem] = 0
            profit -= P[i_rem]
            volume -= V[i_rem]
            tabu_until[i_rem] = it + duree_tabou + 1
        else:
            x[i_rem] = 0
            x[j_add] = 1
            profit += P[j_add] - P[i_rem]
            volume += V[j_add] - V[i_rem]
            tabu_until[i_rem] = it + duree_tabou + 1
            tabu_until[j_add] = it + duree_tabou + 1

        # Mise à jour de la meilleure solution globale
        if profit > meilleur_profit:
            meilleur_profit = profit
            meilleur_volume = volume
            meilleure_sol = x.copy()
            sans_amelioration = 0
        else:
            sans_amelioration += 1

        if sans_amelioration >= max_sans_amelioration:
            break

    return meilleure_sol, meilleur_profit, meilleur_volume
