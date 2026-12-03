"""Exploration rapide des données : ce qu'on y voit justifie le choix du modèle.

Produit figures/exploration.png avec trois vues :
  (a) missions par jour (moyenne glissante 7 jours) -> tendances, jour férié
  (b) profil par jour de semaine                    -> saisonnalité hebdomadaire forte
  (c) profil horaire                                -> pics propres à chaque zone
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from commun import DOSSIER_FIGURES, JOURS_FERIES, JOURS_SEMAINE, charger_missions, comptes_journaliers


def main():
    DOSSIER_FIGURES.mkdir(exist_ok=True)
    df = charger_missions()
    daily = comptes_journaliers(df)

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(18, 5))

    daily.rolling(7).mean().plot(ax=a, legend=False)
    for j in JOURS_FERIES:
        a.axvline(j, color="orange", ls="--")
        a.text(j, a.get_ylim()[1] * .97, " férié", color="orange", va="top")
    a.set_title("(a) Missions par jour – moyenne glissante sur 7 jours")
    a.set_ylabel("Missions / jour")
    a.set_xlabel("")
    a.grid(alpha=.3)

    dow = daily.groupby(daily.index.dayofweek).mean()
    (dow / dow.mean()).set_axis(JOURS_SEMAINE, axis=0).plot(ax=b, marker="o", legend=False)
    b.axhline(1, color="gray", lw=.8)
    b.set_title("(b) Effet du jour de la semaine (1 = moyenne de la zone)")
    b.grid(alpha=.3)

    heure = df.groupby(["heure_h", "zone"]).size().unstack(fill_value=0)
    (100 * heure / heure.sum()).plot(ax=c, marker=".", legend=False)
    c.set_title("(c) Répartition des missions dans la journée")
    c.set_xlabel("Heure")
    c.set_ylabel("% des missions de la zone")
    c.set_xticks(range(0, 24, 3))
    c.grid(alpha=.3)

    handles, labels = c.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(DOSSIER_FIGURES / "exploration.png", dpi=150)
    print("Figure écrite :", DOSSIER_FIGURES / "exploration.png")

    print("\nMissions par zone et par semaine (moyenne) :")
    print((daily.mean() * 7).round(0).to_string())


if __name__ == "__main__":
    main()
