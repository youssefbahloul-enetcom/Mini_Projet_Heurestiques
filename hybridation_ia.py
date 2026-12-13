"""
Bonus IA : Hybridation GRASP + Apprentissage par Renforcement (Q-Learning).

Principe :
  Dans le GRASP classique, le paramètre alpha de la RCL est fixé à l'avance.
  Ici, un agent de Q-Learning apprend en ligne à choisir le meilleur alpha
  parmi un ensemble discret d'actions selon l'état de progression de la recherche.
"""

import random
from typing import Dict, List, Optional, Tuple

from heuristiques import heuristique_randomisee, recherche_locale


def _determiner_etat(sans_amelioration: int) -> int:
    """
    Discrétise l'état de la recherche en 3 régimes :
      - 0 : progression récente (0 itération sans amélioration)
      - 1 : stagnation modérée (1 à 5 itérations sans amélioration)
      - 2 : forte stagnation (> 5 itérations sans amélioration -> besoin de diversifier)
    """
    if sans_amelioration == 0:
        return 0
    if sans_amelioration <= 5:
        return 1
    return 2


def grasp_qlearning(
    P: List[int],
    V: List[int],
    C: int,
    nb_iter: int = 60,
    alphas: Optional[List[float]] = None,
    lr: float = 0.2,
    gamma: float = 0.5,
    epsilon_init: float = 0.35,
    epsilon_min: float = 0.05,
    strategie_rl: str = "best",
    seed: Optional[int] = 42,
) -> Tuple[List[int], int, int, Dict[float, int]]:
    """
    Hybridation GRASP + Q-Learning :
      - États S = {0, 1, 2} (niveau de stagnation de la recherche)
      - Actions A = valeurs possibles de alpha (ex: [0.05, 0.15, 0.30, 0.50, 0.70])
      - Politique epsilon-gloutonne avec décroissance de epsilon
      - Mise à jour Q(s, a) <- Q(s, a) + lr * (r + gamma * max_a' Q(s', a') - Q(s, a))

    Retourne : (meilleure_sol, meilleur_profit, meilleur_volume, historique_alphas)
    """
    if alphas is None:
        alphas = [0.05, 0.15, 0.30, 0.50, 0.70]

    rng = random.Random(seed)
    n = len(P)
    num_actions = len(alphas)

    # Table Q[etat][action_idx] initialisée à 0.0
    q_table = [[0.0 for _ in range(num_actions)] for _ in range(3)]
    usage_alphas: Dict[float, int] = {a: 0 for a in alphas}

    meilleure_sol = [0] * n
    meilleur_profit = 0
    meilleur_volume = 0
    sans_amelioration = 0

    for it in range(nb_iter):
        etat = _determiner_etat(sans_amelioration)
        # Décroissance linéaire de l'exploration epsilon
        epsilon = max(
            epsilon_min,
            epsilon_init - (epsilon_init - epsilon_min) * (it / max(1, nb_iter - 1)),
        )

        # Choix de l'action (alpha) par politique epsilon-gloutonne
        if rng.random() < epsilon:
            action_idx = rng.randrange(num_actions)
        else:
            q_etat = q_table[etat]
            max_q = max(q_etat)
            # Départage aléatoire en cas d'égalité
            meilleurs = [idx for idx, q in enumerate(q_etat) if q == max_q]
            action_idx = rng.choice(meilleurs)

        alpha_choisi = alphas[action_idx]
        usage_alphas[alpha_choisi] += 1

        # Étape GRASP : construction randomisée (Q3) + recherche locale (Q2)
        s_init, _, _ = heuristique_randomisee(P, V, C, alpha=alpha_choisi, rng=rng)
        s_loc, profit_loc, volume_loc = recherche_locale(
            s_init, P, V, C, strategie=strategie_rl
        )

        # Calcul de la récompense r pour l'agent RL
        if profit_loc > meilleur_profit:
            gain_relatif = (
                (profit_loc - meilleur_profit) / meilleur_profit
                if meilleur_profit > 0
                else 1.0
            )
            recompense = 10.0 + 100.0 * gain_relatif
            meilleur_profit = profit_loc
            meilleur_volume = volume_loc
            meilleure_sol = s_loc
            sans_amelioration = 0
        else:
            sans_amelioration += 1
            if meilleur_profit > 0 and profit_loc >= 0.98 * meilleur_profit:
                recompense = 1.0
            elif meilleur_profit > 0 and profit_loc >= 0.95 * meilleur_profit:
                recompense = 0.2
            else:
                recompense = -0.5

        # Mise à jour de la Q-table selon l'équation de Bellman (Q-Learning)
        etat_suivant = _determiner_etat(sans_amelioration)
        cible = recompense + gamma * max(q_table[etat_suivant])
        q_table[etat][action_idx] += lr * (cible - q_table[etat][action_idx])

    return meilleure_sol, meilleur_profit, meilleur_volume, usage_alphas
