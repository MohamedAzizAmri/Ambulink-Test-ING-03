"""Comparaison de la prévision à la "vérité terrain" (possible car les données sont synthétiques).

Dans la vraie vie on ne connaît jamais l'intensité réelle de la semaine à venir. Ici, comme
c'est nous qui avons écrit le générateur, on peut calculer l'espérance exacte du nombre de
missions de la semaine du 30/11 et voir si la prévision s'en approche.
"""

import numpy as np
import pandas as pd

from commun import DOSSIER_RESULTATS
from generer_donnees import NB_SEMAINES, ZONES


def esperance_semaine_suivante() -> pd.Series:
    jours_futurs = range(NB_SEMAINES * 7, NB_SEMAINES * 7 + 7)       # indices 91..97
    out = {}
    for zone, cfg in ZONES.items():
        effet = np.array(cfg["jours"]) / np.mean(cfg["jours"])
        out[zone] = sum(cfg["base"] * effet[i % 7] * (1 + cfg["tendance"]) ** (i / 7)
                        for i in jours_futurs)                      # l'aléa quotidien a une moyenne de 1
    return pd.Series(out)


if __name__ == "__main__":
    prev = pd.read_csv(DOSSIER_RESULTATS / "previsions_semaine_suivante.csv", index_col="zone")
    vrai = esperance_semaine_suivante()
    t = pd.DataFrame({"esperance_vraie": vrai.round(1),
                      "prevision": prev.loc[vrai.index, "prevision"],
                      "bas": prev.loc[vrai.index, "bas"], "haut": prev.loc[vrai.index, "haut"]})
    t["ecart_pct"] = (100 * (t["prevision"] / t["esperance_vraie"] - 1)).round(1)
    t["dans_IC80"] = (t["esperance_vraie"] >= t["bas"]) & (t["esperance_vraie"] <= t["haut"])
    t.to_csv(DOSSIER_RESULTATS / "verite_terrain.csv")
    print(t.to_string())
