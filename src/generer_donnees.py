"""Génère 3 mois de missions fictives (date, heure, zone) pour AmbuLink.

Principe : pour chaque zone et chaque jour, on tire un nombre de missions
selon une loi de Poisson dont l'intensité dépend de :
    base de la zone  x  effet jour de semaine  x  tendance  x  aléa quotidien
Puis on répartit les missions dans la journée selon un profil horaire propre à la zone.

Toutes les hypothèses sont ICI, en clair, pour qu'on puisse les discuter.
Les données sont 100 % fictives.

Usage :  python src/generer_donnees.py [--graine 42]
"""

import argparse

import numpy as np
import pandas as pd

from commun import CSV_MISSIONS, JOURS_FERIES

DEBUT = "2026-08-31"  # un lundi
NB_SEMAINES = 13      # 13 x 7 = 91 jours, soit 3 mois
SIGMA_ALEA_JOUR = 0.08  # aléa "de la journée" commun à toutes les heures (surdispersion)

# Chaque zone a : un volume moyen/jour, un effet jour de semaine (Lun..Dim),
# une tendance hebdomadaire (% par semaine) et un profil horaire
# (liste de pics (heure, largeur, poids) + un plancher pour le fond de nuit).
ZONES = {
    "Tunis Centre": dict(           # affaires, administrations, hôpitaux : semaine > week-end
        base=38,
        jours=[1.10, 1.10, 1.08, 1.08, 1.05, 0.82, 0.77],
        tendance=+0.004,
        pics=[(9, 2.0, 1.0), (13, 2.0, 0.5), (18, 2.2, 0.9)],
        plancher=0.12,
    ),
    "Ariana": dict(                 # résidentiel dense, population en croissance
        base=28,
        jours=[0.96, 0.96, 0.96, 0.98, 1.00, 1.08, 1.06],
        tendance=+0.008,
        pics=[(8, 1.8, 0.8), (19, 2.5, 1.0)],
        plancher=0.18,
    ),
    "Ben Arous": dict(              # zone industrielle : pics aux changements d'équipes (3x8)
        base=24,
        jours=[1.15, 1.15, 1.12, 1.10, 1.08, 0.72, 0.68],
        tendance=0.0,
        pics=[(6, 1.2, 1.0), (14, 1.2, 0.9), (22, 1.2, 0.8)],
        plancher=0.10,
    ),
    "La Marsa": dict(               # littoral résidentiel/loisirs : vendredi-samedi soir, fin de saison
        base=16,
        jours=[0.82, 0.82, 0.88, 0.95, 1.15, 1.30, 1.08],
        tendance=-0.012,
        pics=[(15, 2.5, 0.6), (21.5, 2.2, 1.0)],
        plancher=0.12,
    ),
    "La Goulette - Carthage": dict(  # port, tourisme : fin de saison touristique
        base=12,
        jours=[0.95, 0.92, 0.95, 1.00, 1.12, 1.18, 0.88],
        tendance=-0.015,
        pics=[(11, 2.5, 0.8), (17, 2.5, 0.9)],
        plancher=0.15,
    ),
}


def profil_horaire(pics, plancher) -> np.ndarray:
    """Probabilité qu'une mission tombe à chaque heure 0..23 (somme = 1)."""
    h = np.arange(24)
    p = np.full(24, float(plancher))
    for centre, largeur, poids in pics:
        ecart = np.minimum(np.abs(h - centre), 24 - np.abs(h - centre))  # distance circulaire
        p += poids * np.exp(-0.5 * (ecart / largeur) ** 2)
    return p / p.sum()


def generer(graine: int) -> pd.DataFrame:
    rng = np.random.default_rng(graine)
    jours = pd.date_range(DEBUT, periods=NB_SEMAINES * 7, freq="D")
    lignes = []

    for zone, cfg in ZONES.items():
        effet_jour = np.array(cfg["jours"]) / np.mean(cfg["jours"])  # moyenne = 1
        profil = profil_horaire(cfg["pics"], cfg["plancher"])

        for i, jour in enumerate(jours):
            # Un jour férié se comporte comme un dimanche.
            dow = 6 if jour in JOURS_FERIES else jour.dayofweek
            tendance = (1 + cfg["tendance"]) ** (i / 7)
            alea = rng.lognormal(-SIGMA_ALEA_JOUR**2 / 2, SIGMA_ALEA_JOUR)
            intensite = cfg["base"] * effet_jour[dow] * tendance * alea

            n = rng.poisson(intensite)
            heures = rng.choice(24, size=n, p=profil)
            minutes = rng.integers(0, 60, size=n)
            for h, m in zip(heures, minutes):
                lignes.append((jour.date().isoformat(), f"{h:02d}:{m:02d}", zone))

    df = pd.DataFrame(lignes, columns=["date", "heure", "zone"])
    return df.sort_values(["date", "heure", "zone"]).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--graine", type=int, default=42, help="graine aléatoire (reproductibilité)")
    args = ap.parse_args()

    df = generer(args.graine)
    CSV_MISSIONS.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_MISSIONS, index=False)

    print(f"{len(df)} missions écrites dans {CSV_MISSIONS}")
    print(f"Période : {df['date'].min()} -> {df['date'].max()}")
    print(df.groupby("zone").size().rename("missions").to_string())
