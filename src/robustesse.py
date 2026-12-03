"""Étude de robustesse : la comparaison des méthodes tient-elle sur d'autres tirages ?

Un seul jeu de données = une seule "réalisation" du hasard, et 25 prévisions de test
seulement. Ici on régénère N jeux de données fictifs (mêmes hypothèses, graines
différentes), on rejoue tout le backtest sur chacun, et on regarde quelle méthode
gagne le plus souvent.

Usage :  python src/robustesse.py [--n 100]
"""

import argparse

import numpy as np
import pandas as pd

from commun import DOSSIER_RESULTATS, JOURS_FERIES
from generer_donnees import generer
from prevision import METHODES, backtest, resumer


def main(n: int):
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    lignes = []
    for graine in range(1000, 1000 + n):
        df = generer(graine)
        df["date"] = pd.to_datetime(df["date"])
        jours = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
        daily = df.groupby(["date", "zone"]).size().unstack(fill_value=0).reindex(jours, fill_value=0)
        bt = backtest(daily, np.random.default_rng(graine), n_sim=0)   # sans intervalles : plus rapide
        _, g = resumer(bt)
        lignes.append(g["WAPE_pct"].rename(graine))
    wape = pd.DataFrame(lignes)
    wape.columns = list(METHODES)

    gagnant = wape.idxmin(axis=1).value_counts().reindex(list(METHODES), fill_value=0)
    resume = pd.DataFrame({
        "WAPE_moyen_pct": wape.mean(),
        "ecart_type": wape.std(),
        "victoires_sur_N": gagnant,
        "mieux_que_naif_pct": [(wape[m] < wape["naif"]).mean() * 100 for m in METHODES],
    })
    resume.round(2).to_csv(DOSSIER_RESULTATS / "robustesse_resume.csv")
    print(f"=== {n} jeux de données simulés (WAPE de backtest, en %) ===")
    print(resume.round(2).to_string())

    # Écart apparié GLM - moyenne 4 semaines (même jeu de données pour les deux)
    diff = wape["glm"] - wape["moy4"]
    se = diff.std() / np.sqrt(len(diff))
    print(f"\nÉcart de WAPE GLM - moy4 : {diff.mean():+.2f} pt (erreur-type {se:.2f}) ; "
          f"GLM meilleur dans {(diff < 0).mean() * 100:.0f} % des jeux de données")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    main(ap.parse_args().n)
