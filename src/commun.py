"""Éléments partagés par les trois scripts : chemins, calendrier, chargement des données."""

from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
CSV_MISSIONS = RACINE / "data" / "missions.csv"
DOSSIER_FIGURES = RACINE / "figures"
DOSSIER_RESULTATS = RACINE / "resultats"

# Jours fériés pris en compte (Tunisie). Sur la période simulée (31/08 -> 29/11/2026),
# un seul jour férié national : la Fête de l'Évacuation, le 15 octobre.
JOURS_FERIES = pd.to_datetime(["2026-10-15"])

JOURS_SEMAINE = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]


def charger_missions() -> pd.DataFrame:
    """Lit le CSV (une ligne = une mission) et ajoute la colonne `heure_h` (0-23)."""
    df = pd.read_csv(CSV_MISSIONS, parse_dates=["date"])
    df["heure_h"] = df["heure"].str[:2].astype(int)
    return df


def comptes_journaliers(df: pd.DataFrame) -> pd.DataFrame:
    """Table (jour x zone) du nombre de missions, en incluant les jours à 0 mission."""
    jours = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    comptes = df.groupby(["date", "zone"]).size().unstack(fill_value=0)
    return comptes.reindex(jours, fill_value=0)
