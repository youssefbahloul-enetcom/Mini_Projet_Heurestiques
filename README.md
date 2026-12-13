# Mini-Projet : Heuristiques et Métaheuristiques — Problème du Sac-à-Dos 0/1 (PSAD)


---

## 1. Modélisation mathématique du problème (PSAD)

Étant donné un ensemble de $n$ objets et un sac de capacité maximale $C$, chaque objet $j \in \{1, \dots, n\}$ possède un profit $p_j$ et un volume $v_j$. L'objectif est de maximiser le profit total sans dépasser la capacité du sac :

$$\max \sum_{j=1}^{n} p_j x_j$$

$$\text{s.c.} \quad \sum_{j=1}^{n} v_j x_j \le C, \qquad x_j \in \{0, 1\} \quad \forall j \in \{1, \dots, n\}$$

Une solution est représentée par un **vecteur binaire** $x = (x_1, \dots, x_n) \in \{0,1\}^n$ où $x_j = 1$ si l'objet $j$ est sélectionné et $0$ sinon.

---

## 2. Architecture du projet

```text
PSAD with python/
├── all.txt                # Liste des 25 instances à traiter automatiquement
├── test*-SC(*).txt        # 25 instances fortement corrélées (n = 100 à 2000)
├── instance_loader.py     # Lecture automatique des instances + vérification de capacité
├── heuristiques.py        # Q1 (Glouton), Q2 (Recherche locale), Q3 (Glouton randomisé)
├── metaheuristiques.py    # Q4 (GRASP) et Q5 (Recherche Tabou simple)
├── hybridation_ia.py      # Bonus IA : GRASP piloté par Q-Learning
├── export_excel.py        # Export formaté des résultats vers Résultats.xlsx
├── main.py                # Script principal (exécution complète + chronométrage)
├── tests.py               # Tests unitaires et validation de réalisabilité
├── Résultats.xlsx         # Fichier Excel généré par main.py
└── README.md              # Documentation du projet
```

### Description des modules et fonctions

| Fichier | Fonctions principales | Rôle |
|---|---|---|
| `instance_loader.py` | `lire_liste_instances`, `lire_instance`, `evaluer_solution`, `verifier_solution_stricte` | Charge `all.txt` et chaque fichier d'instance ; calcule profit/volume et vérifie strictement $x_j \in \{0,1\}$ et $\sum v_j x_j \le C$. |
| `heuristiques.py` | `heuristique_constructive`, `recherche_locale`, `heuristique_randomisee` | Implémente les questions 1, 2 et 3. |
| `metaheuristiques.py` | `grasp`, `recherche_tabou` | Implémente les questions 4 et 5. |
| `hybridation_ia.py` | `grasp_qlearning` | Implémente le bonus d'hybridation IA (Apprentissage par Renforcement). |
| `export_excel.py` | `exporter_resultats_excel` | Crée `Résultats.xlsx` avec les feuilles `Résultats détaillés` et `Synthèse`. |
| `main.py` | `executer_benchmark`, `optimum_exact_pd` | Exécute les 6 approches sur les 25 instances, chronomètre via `time.perf_counter()` et génère `Résultats.xlsx`. |
| `tests.py` | `tester_petit_exemple`, `tester_instance_reelle` | Valide les algorithmes sur un petit exemple vérifié à la main et sur `test100-SC(1).txt`. |

---

## 3. Format des instances

Le fichier `all.txt` contient le nombre total d'instances (`25`) sur la première ligne, suivi du nom des 25 fichiers (`test100-SC(1).txt` à `test2000-SC(5).txt`, 5 instances pour chaque taille $n \in \{100, 250, 500, 1000, 2000\}$).

Chaque fichier d'instance suit la structure :
- **Ligne 1 :** $n$ (nombre d'objets)
- **Ligne 2 :** $C$ (capacité maximale du sac, comprise entre $101$ et $494$ selon les instances)
- **Lignes 3 à $n+2$ :** `p_j  v_j` (profit et volume de l'objet $j$)

Les instances sont de type **SC (*Strongly Correlated*)** avec $p_j = v_j + 10$.

---

## 4. Méthodes implémentées

### Q1 — Heuristique constructive (`heuristique_constructive`)
- **Principe :** Algorithme glouton triant les objets par **densité décroissante** $d_j = p_j / v_j$ (départage par profit décroissant puis volume croissant) et ajoutant chaque objet tant que `volume_total + V[j] <= C`.
- **Sortie :** Solution initiale réalisable $S_0$.
- **Complexité :** $O(n \log n)$.

### Q2 — Recherche locale à partir de $S_0$ (`recherche_locale`)
- **Voisinage $N(s)$ :**
  1. **1-flip (ajout)** : passage d'un objet $j$ de $0 \to 1$ si $V(s) + v_j \le C$.
  2. **Swap (échange 1-pour-1)** : retrait d'un objet $i \in s$ ($1 \to 0$) et ajout d'un objet $j \notin s$ ($0 \to 1$) si $V(s) - v_i + v_j \le C$.
- **Stratégie d'exploration :** **Descente la plus rapide (*Best-Improvement*)** (ou *First-Improvement* via `strategie="first"`), s'arrêtant dès qu'aucun voisin n'améliore strictement la solution (optimum local).
- **Optimisation :** Précalcul du meilleur objet hors sac par capacité résiduelle $w \in [0, C]$, ramenant l'exploration d'une itération à **$O(n + C)$**.

### Q3 — Heuristique constructive randomisée (`heuristique_randomisee`)
- **Principe :** À chaque étape, construction d'une **RCL (*Restricted Candidate List*)** des objets admissibles ($V(s) + v_j \le C$) dont la densité vérifie :
  $$d_j \ge d_{\max} - \alpha \cdot (d_{\max} - d_{\min})$$
  puis sélection aléatoire uniforme d'un objet dans la RCL.
- **Paramètre $\alpha$ :** fixé par défaut à `0.3` (compromis entre glouton $\alpha=0$ et aléatoire $\alpha=1$).
- **Complexité :** $O(n \cdot |S|) \le O(n^2)$.

### Q4 — Métaheuristique GRASP (`grasp`)
- **Principe :** Procédure itérative **multi-départ** en `nb_iter = 50` itérations indépendantes combinant :
  1. Construction randomisée (Q3),
  2. Amélioration par recherche locale (Q2),
  3. Conservation de la meilleure solution globale rencontrée.
- **Critère d'arrêt :** nombre maximal d'itérations (`nb_iter = 50`).

### Q5 — Recherche Tabou simple (`recherche_tabou`)
- **Voisinage :** Union de `add` (ajout $0 \to 1$), `rem` (retrait $1 \to 0$, pour quitter un optimum local même en dégradant le profit) et `swap` (échange 1-pour-1).
- **Liste tabou :** Mémoire à court terme basée sur les attributs / mouvements inverses de durée fixe `duree_tabou = 10` itérations (`tabu_until[j] = it + duree_tabou + 1`). Tout objet modifié ne peut pas changer de nouveau d'état pendant 10 itérations.
- **Critère d'aspiration :** Un mouvement tabou est accepté s'il produit une solution réalisable strictement meilleure que le record global $s^*$.
- **Critères d'arrêt :** `max_iter = 150` itérations ou `max_sans_amelioration = 60` itérations consécutives sans améliorer $s^*$.
- **Complexité :** $O(\text{max\_iter} \times (n + C))$.

### Bonus IA — GRASP + Q-Learning (`grasp_qlearning`)
- **Principe :** Un agent d'apprentissage par renforcement (**Q-Learning**) ajuste dynamiquement le paramètre $\alpha \in \{0.05,\; 0.15,\; 0.30,\; 0.50,\; 0.70\}$ au cours des `nb_iter = 60` itérations de GRASP.
- **Modélisation RL :**
  - **États (3) :** `0` (amélioration récente), `1` (stagnation 1–5 itérations), `2` (stagnation $>5$ itérations).
  - **Politique :** $\varepsilon$-gloutonne avec décroissance linéaire de $\varepsilon$ (`0.35` $\to$ `0.05`).
  - **Récompense :** forte si un nouveau record global est trouvé, modérée si la solution reste à $\ge 95\%$–$98\%$ du record, négative ($-0.5$) sinon.
  - **Mise à jour Bellman :** $Q(s, \alpha) \leftarrow Q(s, \alpha) + \eta \left[ r + \gamma \max_{\alpha'} Q(s', \alpha') - Q(s, \alpha) \right]$ avec $\eta = 0.2$ et $\gamma = 0.5$.

---

## 5. Installation et exécution

### Prérequis
- Python 3.10+
- Dépendances : `numpy`, `openpyxl`

```bash
pip install numpy openpyxl
```

### Lancer les tests unitaires
```bash
python tests.py
```

### Lancer le benchmark complet et générer `Résultats.xlsx`
```bash
python main.py
```

---

## 6. Résultats synthétiques (25 instances)

Les résultats détaillés et les temps d'exécution sont enregistrés dans `Résultats.xlsx` (avec comparaison à l'optimum exact de référence $Z^*$ calculé par programmation dynamique dans `optimum_exact_pd`).

| Méthode | Profit moyen | Temps moyen (s) | Gap moyen vs $Z^*$ (%) | Nb fois meilleure / 25 |
|---|---:|---:|---:|---:|
| Q1 Glouton | 570,92 | 0,000479 | 1,294 % | 3 |
| Q2 Rech. Locale | 575,04 | 0,000508 | 0,000 % | 25 |
| Q3 Randomisée ($\alpha=0{,}3$) | 569,72 | 0,010017 | 1,394 % | 4 |
| Q4 GRASP (50 itér.) | 575,04 | 0,551566 | 0,000 % | 25 |
| Q5 Tabou (150 itér.) | 575,04 | 0,018475 | 0,000 % | 25 |
| Bonus GRASP + Q-Learning (60 itér.) | 575,04 | 0,691250 | 0,000 % | 25 |

### Interprétation principale
Sur ces instances fortement corrélées ($p_j = v_j + 10$), le glouton Q1 privilégie les petits objets (densité maximale) mais laisse parfois une petite capacité résiduelle inutilisée. L'ajout du voisinage `swap` dans la recherche locale Q2 permet de combler exactement la capacité du sac et d'atteindre l'optimum sur les 25 instances. Sur ces 25 instances, Q2 offre le meilleur compromis entre profit et temps. Elle atteint le m?me optimum que GRASP, Tabou et le bonus IA sur chaque instance, avec le temps moyen le plus faible de ces quatre m?thodes, m?me en incluant la construction de S0. Le bonus illustre l'ajustement de l'alpha par Q-Learning et atteint le m?me profit final que GRASP classique sur ces instances.
