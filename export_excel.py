"""
Module d'export des résultats expérimentaux vers un fichier Excel nommé Résultats.xlsx.
"""

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


METHODES = [
    ("Q1_Glouton", "Q1 Glouton"),
    ("Q2_RL", "Q2 Rech. Locale"),
    ("Q3_Random", "Q3 Randomisée"),
    ("Q4_GRASP", "Q4 GRASP"),
    ("Q5_Tabou", "Q5 Tabou"),
    ("Bonus_QL_GRASP", "Bonus GRASP+QL"),
]


def exporter_resultats_excel(
    resultats: List[Dict[str, Any]],
    chemin_sortie: str | Path = "Résultats.xlsx",
) -> Path:
    """
    Exporte les résultats (valeur objectif, temps d'exécution, volume, validité)
    de chaque approche pour toutes les instances dans un fichier Excel structuré.
    """
    chemin_sortie = Path(chemin_sortie)
    wb = openpyxl.Workbook()

    # --- Styles ---
    header_fill = PatternFill("solid", fgColor="1F4E78")
    sub_fill = PatternFill("solid", fgColor="D9E1F2")
    best_fill = PatternFill("solid", fgColor="E2EFDA")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    bold_font = Font(name="Calibri", size=10, bold=True)
    base_font = Font(name="Calibri", size=10)
    thin_side = Side(style="thin", color="BFBFBF")
    border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    # =========================================================================
    # Feuille 1 : Résultats détaillés (toutes les instances et toutes les approches)
    # =========================================================================
    ws1 = wb.active
    ws1.title = "Résultats détaillés"

    entetes = ["Instance", "n", "C", "Optimum_Ref"]
    for _, label in METHODES:
        entetes.extend([f"{label} - Valeur", f"{label} - Temps (s)", f"{label} - Vol/C"])
    entetes.extend(["Meilleure Heuristique", "Gap vs Opt (%)"])

    ws1.append(entetes)
    for col_idx in range(1, len(entetes) + 1):
        cell = ws1.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border
    ws1.row_dimensions[1].height = 28

    for row_idx, res in enumerate(resultats, start=2):
        opt = res["optimum_ref"]
        meilleur_heur = max(res[cle]["valeur"] for cle, _ in METHODES)
        gap_pct = ((opt - meilleur_heur) / opt * 100.0) if opt > 0 else 0.0

        ligne: List[Any] = [res["instance"], res["n"], res["C"], opt]
        for cle, _ in METHODES:
            m = res[cle]
            ligne.extend(
                [
                    m["valeur"],
                    round(m["temps"], 6),
                    f"{m['volume']}/{res['C']}",
                ]
            )
        ligne.extend([meilleur_heur, round(gap_pct, 2)])
        ws1.append(ligne)

        for col_idx in range(1, len(entetes) + 1):
            cell = ws1.cell(row=row_idx, column=col_idx)
            cell.font = base_font
            cell.border = border
            cell.alignment = Alignment(
                horizontal="left" if col_idx == 1 else "center", vertical="center"
            )

        # Mettre en évidence les valeurs atteignant le meilleur résultat heuristique
        for m_idx, (cle, _) in enumerate(METHODES):
            val_col = 5 + m_idx * 3
            if res[cle]["valeur"] == meilleur_heur:
                ws1.cell(row=row_idx, column=val_col).fill = best_fill
                ws1.cell(row=row_idx, column=val_col).font = bold_font

    ws1.freeze_panes = "B2"

    # =========================================================================
    # Feuille 2 : Synthèse par taille d'instance (pour le rapport)
    # =========================================================================
    ws2 = wb.create_sheet(title="Synthèse")
    entetes2 = [
        "Taille n",
        "Nb instances",
        "Méthode",
        "Profit moyen",
        "Temps moyen (s)",
        "Gap moyen vs Opt (%)",
        "Nb fois meilleure",
    ]
    ws2.append(entetes2)
    for col_idx in range(1, len(entetes2) + 1):
        cell = ws2.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = border
    ws2.row_dimensions[1].height = 24

    groupes: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for res in resultats:
        groupes[res["n"]].append(res)

    row_s = 2
    for taille in sorted(groupes.keys()):
        sous_liste = groupes[taille]
        for cle, label in METHODES:
            profits = [r[cle]["valeur"] for r in sous_liste]
            temps = [r[cle]["temps"] for r in sous_liste]
            gaps = [
                ((r["optimum_ref"] - r[cle]["valeur"]) / r["optimum_ref"] * 100.0)
                if r["optimum_ref"] > 0
                else 0.0
                for r in sous_liste
            ]
            meilleurs_ligne = [
                max(r[c]["valeur"] for c, _ in METHODES) for r in sous_liste
            ]
            nb_best = sum(1 for p, mb in zip(profits, meilleurs_ligne) if p == mb)

            ws2.append(
                [
                    taille,
                    len(sous_liste),
                    label,
                    round(sum(profits) / len(profits), 2),
                    round(sum(temps) / len(temps), 6),
                    round(sum(gaps) / len(gaps), 3),
                    nb_best,
                ]
            )
            for col_idx in range(1, len(entetes2) + 1):
                cell = ws2.cell(row=row_s, column=col_idx)
                cell.font = base_font
                cell.border = border
                cell.alignment = Alignment(horizontal="center", vertical="center")
            row_s += 1

    # Ligne de synthèse globale (toutes les 25 instances)
    ws2.cell(row=row_s, column=1, value="GLOBAL (25 instances)").font = bold_font
    for col_idx in range(1, len(entetes2) + 1):
        ws2.cell(row=row_s, column=col_idx).fill = sub_fill
        ws2.cell(row=row_s, column=col_idx).border = border
    row_s += 1

    for cle, label in METHODES:
        profits = [r[cle]["valeur"] for r in resultats]
        temps = [r[cle]["temps"] for r in resultats]
        gaps = [
            ((r["optimum_ref"] - r[cle]["valeur"]) / r["optimum_ref"] * 100.0)
            if r["optimum_ref"] > 0
            else 0.0
            for r in resultats
        ]
        meilleurs_ligne = [max(r[c]["valeur"] for c, _ in METHODES) for r in resultats]
        nb_best = sum(1 for p, mb in zip(profits, meilleurs_ligne) if p == mb)

        ws2.append(
            [
                "Toutes",
                len(resultats),
                label,
                round(sum(profits) / len(profits), 2),
                round(sum(temps) / len(temps), 6),
                round(sum(gaps) / len(gaps), 3),
                nb_best,
            ]
        )
        for col_idx in range(1, len(entetes2) + 1):
            cell = ws2.cell(row=row_s, column=col_idx)
            cell.font = bold_font if cle == "Bonus_QL_GRASP" else base_font
            cell.border = border
            cell.alignment = Alignment(horizontal="center", vertical="center")
        row_s += 1

    # Ajustement automatique des largeurs de colonnes
    for ws in (ws1, ws2):
        for col_idx in range(1, ws.max_column + 1):
            col_letter = get_column_letter(col_idx)
            max_len = max(
                len(str(ws.cell(row=r, column=col_idx).value or ""))
                for r in range(1, ws.max_row + 1)
            )
            ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 26)

    wb.save(chemin_sortie)
    return chemin_sortie
