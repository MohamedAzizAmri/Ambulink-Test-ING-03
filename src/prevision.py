"""Prévision du nombre de missions de la semaine suivante, par zone.

Étapes :
  1. On agrège les missions en comptes JOURNALIERS par zone (91 points par zone,
     au lieu de 13 seulement si on agrégeait par semaine).
  2. On compare 4 méthodes par BACKTEST (on rejoue le passé : pour chaque semaine test,
     on n'utilise que les données antérieures, on prédit, puis on compare au réel).
  3. On prévoit la semaine du 30/11 au 06/12/2026 avec la méthode retenue,
     avec un intervalle d'incertitude à 80 %.

Usage :  python src/prevision.py
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from commun import (DOSSIER_FIGURES, DOSSIER_RESULTATS, JOURS_FERIES, JOURS_SEMAINE,
                    charger_missions, comptes_journaliers)

GRAINE = 42
MIN_SEMAINES_APPRENTISSAGE = 8   # on ne teste qu'à partir de la 9e semaine
N_SIM = 4000                     # tirages pour l'intervalle d'incertitude
NIVEAU = 0.80                    # niveau de l'intervalle (80 %)
METHODE_FINALE = "glm"           # méthode retenue après backtest + robustesse (voir README)

METHODES = {
    "naif": "Naïf (semaine précédente)",
    "moy4": "Moyenne des 4 dernières semaines",
    "glm": "GLM Poisson (jour + férié)",
    "glm_tendance": "GLM Poisson (jour + férié + tendance)",
}


# ----------------------------------------------------------------------------------------
# GLM de Poisson, écrit "à la main" (algorithme IRLS) : pas de dépendance supplémentaire
# ----------------------------------------------------------------------------------------
def matrice_explicative(dates: pd.DatetimeIndex, tendance: bool, ferie: bool,
                        t0: pd.Timestamp) -> np.ndarray:
    """Colonnes : constante, 6 indicatrices de jour (Mar..Dim), [férié], [tendance en semaines]."""
    cols = [np.ones(len(dates))]
    cols += [(dates.dayofweek == k).astype(float) for k in range(1, 7)]
    if ferie:
        cols.append(dates.isin(JOURS_FERIES).astype(float))
    if tendance:
        cols.append(((dates - t0).days / 7.0).to_numpy(float))
    return np.column_stack(cols)


def ajuster_poisson(X: np.ndarray, y: np.ndarray, iterations: int = 100):
    """Régression de Poisson (lien log) par moindres carrés repondérés itérés.

    Retourne (beta, covariance de beta, phi) ; phi = surdispersion (Pearson chi2 / ddl).
    phi > 1 signifie que les comptes varient plus que ne le prévoit une loi de Poisson pure.
    """
    n, p = X.shape
    beta = np.zeros(p)
    beta[0] = np.log(y.mean() + 0.5)
    for _ in range(iterations):
        eta = X @ beta
        mu = np.exp(eta)
        z = eta + (y - mu) / mu                       # variable de travail
        A = X.T @ (mu[:, None] * X) + 1e-9 * np.eye(p)
        nouveau = np.linalg.solve(A, X.T @ (mu * z))
        if np.max(np.abs(nouveau - beta)) < 1e-9:
            beta = nouveau
            break
        beta = nouveau
    mu = np.exp(X @ beta)
    A = X.T @ (mu[:, None] * X) + 1e-9 * np.eye(p)
    cov = np.linalg.inv(A)
    phi = float(np.sum((y - mu) ** 2 / mu) / (n - p))
    return beta, cov, phi


def simuler_semaine(beta, cov, phi, Xf, rng, n_sim=N_SIM) -> np.ndarray:
    """Distribution prédictive du total hebdomadaire (n_sim tirages).

    Deux sources d'incertitude : (1) les paramètres estimés (tirés dans N(beta, phi*cov)),
    (2) le hasard des comptes (Poisson, ou binomiale négative si phi > 1).
    """
    phi = max(phi, 1.0)
    betas = rng.multivariate_normal(beta, phi * cov, size=n_sim)
    mu = np.exp(betas @ Xf.T)                         # (n_sim, 7)
    if phi > 1.0001:
        # Binomiale négative de moyenne mu et de variance phi * mu
        y = rng.negative_binomial(mu / (phi - 1.0), 1.0 / phi)
    else:
        y = rng.poisson(mu)
    return y.sum(axis=1)


# ----------------------------------------------------------------------------------------
# Les 4 méthodes comparées. Entrée : série journalière d'apprentissage (finit un dimanche)
# ----------------------------------------------------------------------------------------
def prevoir(methode: str, serie: pd.Series, dates_futures: pd.DatetimeIndex, rng, n_sim: int = N_SIM):
    """Retourne (prévision journalière de 7 valeurs, tirages du total hebdo ou None)."""
    assert dates_futures[0].dayofweek == 0 and serie.index[-1].dayofweek == 6

    if methode == "naif":                     # "ce sera comme la semaine dernière"
        return serie.iloc[-7:].to_numpy(float), None

    if methode == "moy4":                     # moyenne par jour de semaine sur 4 semaines
        return serie.iloc[-28:].to_numpy(float).reshape(4, 7).mean(axis=0), None

    avec_tendance = methode == "glm_tendance"
    ferie = bool(serie.index.isin(JOURS_FERIES).any())  # colonne inutile (et singulière) sinon
    t0 = serie.index[0]
    X = matrice_explicative(serie.index, avec_tendance, ferie, t0)
    Xf = matrice_explicative(dates_futures, avec_tendance, ferie, t0)
    beta, cov, phi = ajuster_poisson(X, serie.to_numpy(float))
    tirages = simuler_semaine(beta, cov, phi, Xf, rng, n_sim) if n_sim > 0 else None
    return np.exp(Xf @ beta), tirages


def intervalle(tirages: np.ndarray):
    a = (1 - NIVEAU) / 2
    return np.quantile(tirages, [a, 1 - a])


# ----------------------------------------------------------------------------------------
# Backtest
# ----------------------------------------------------------------------------------------
def backtest(daily: pd.DataFrame, rng, n_sim: int = N_SIM) -> pd.DataFrame:
    nb_semaines = len(daily) // 7
    lignes = []
    for k in range(MIN_SEMAINES_APPRENTISSAGE, nb_semaines):     # k = nb de semaines connues
        train = daily.iloc[: 7 * k]
        test = daily.iloc[7 * k: 7 * (k + 1)]
        for zone in daily.columns:
            for m in METHODES:
                pred, tirages = prevoir(m, train[zone], test.index, rng, n_sim)
                bas, haut = intervalle(tirages) if tirages is not None else (np.nan, np.nan)
                lignes.append(dict(methode=m, zone=zone, semaine=test.index[0],
                                   reel=int(test[zone].sum()), prevu=float(pred.sum()),
                                   bas=bas, haut=haut))
    return pd.DataFrame(lignes)


def resumer(bt: pd.DataFrame):
    bt = bt.assign(erreur=bt["prevu"] - bt["reel"], abs_err=lambda d: (d["prevu"] - d["reel"]).abs())
    par_zone = bt.pivot_table(index="zone", columns="methode", values="abs_err", aggfunc="mean")
    global_ = bt.groupby("methode").apply(
        lambda d: pd.Series(dict(
            MAE=d["abs_err"].mean(),
            WAPE_pct=100 * d["abs_err"].sum() / d["reel"].sum(),
            biais=d["erreur"].mean(),
            couverture_IC80_pct=100 * ((d["reel"] >= d["bas"]) & (d["reel"] <= d["haut"])).mean()
            if d["bas"].notna().any() else np.nan,
        )), include_groups=False)
    return par_zone[list(METHODES)], global_.loc[list(METHODES)]


# ----------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------
def figure_comparaison(par_zone, global_):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw=dict(width_ratios=[2.2, 1]))
    n = len(METHODES)
    larg = 0.8 / n
    x = np.arange(len(par_zone))
    for i, m in enumerate(METHODES):
        a1.bar(x + (i - (n - 1) / 2) * larg, par_zone[m], larg, label=METHODES[m],
               edgecolor="black" if m == METHODE_FINALE else "none", linewidth=1.4)
    a1.set_xticks(x, par_zone.index, rotation=15)
    a1.set_ylabel("Erreur absolue moyenne (missions / semaine)")
    a1.set_title("Erreur du backtest par zone (plus bas = mieux)")
    a1.legend(fontsize=8)
    a1.grid(axis="y", alpha=.3)

    couleurs = ["C3" if m == METHODE_FINALE else "gray" for m in METHODES]
    a2.barh([METHODES[m] for m in METHODES], global_["WAPE_pct"], color=couleurs)
    for i, v in enumerate(global_["WAPE_pct"]):
        a2.text(v + .1, i, f"{v:.1f} %", va="center")
    a2.invert_yaxis()
    a2.set_xlabel("WAPE global (%)")
    a2.set_title("Erreur relative globale")
    a2.set_xlim(0, global_["WAPE_pct"].max() * 1.2)
    fig.tight_layout()
    fig.savefig(DOSSIER_FIGURES / "comparaison_methodes.png", dpi=150)
    plt.close(fig)


def figure_previsions(hebdo, prev, debut_prevision):
    zones = list(hebdo.columns)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    semaine_ferie = hebdo.index[hebdo.index <= JOURS_FERIES[0]][-1]
    for ax, zone in zip(axes.flat, zones):
        h = hebdo[zone]
        p = prev.loc[zone]
        ax.axvspan(semaine_ferie, semaine_ferie + pd.Timedelta(days=7), color="orange", alpha=.15,
                   label="Semaine avec jour férié (15/10)")
        ax.plot(h.index, h.values, "o-", color="C0", label="Missions observées (par semaine)")
        ax.plot([h.index[-1], debut_prevision], [h.values[-1], p["prevision"]], ":", color="gray")
        ax.errorbar([debut_prevision], [p["prevision"]], yerr=[[p["prevision"] - p["bas"]],
                    [p["haut"] - p["prevision"]]], fmt="D", color="C3", capsize=6, ms=8,
                    label=f"Prévision semaine du {debut_prevision:%d/%m} (IC 80 %)")
        ax.plot([debut_prevision], [p["controle_moy4"]], "x", color="gray", ms=9, mew=2,
                label="Contrôle : moyenne des 4 dernières semaines")
        ax.annotate(f"{p['prevision']:.0f}", (debut_prevision, p["prevision"]),
                    textcoords="offset points", xytext=(8, 6), color="C3", fontweight="bold")
        ax.set_title(zone)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
        ax.set_xticks(list(h.index[::2]) + [debut_prevision])
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.grid(alpha=.3)
        ax.set_ylabel("Missions / semaine")
    handles, labels = axes.flat[0].get_legend_handles_labels()

    ax = axes.flat[5]
    ax.axis("off")
    total = prev.attrs["total"]
    lignes = [f"{z} : {prev.loc[z, 'prevision']:.0f}  [{prev.loc[z, 'bas']:.0f} – {prev.loc[z, 'haut']:.0f}]"
              for z in zones]
    texte = (f"Prévision de la semaine du {debut_prevision:%d/%m/%Y}\n"
             f"au {debut_prevision + pd.Timedelta(days=6):%d/%m/%Y}\n\n" + "\n".join(lignes) +
             f"\n\nTOTAL FLOTTE : {total[0]:.0f}  [{total[1]:.0f} – {total[2]:.0f}]")
    ax.text(0.0, 1.0, texte, va="top", fontsize=10.5, family="monospace",
            bbox=dict(boxstyle="round", fc="whitesmoke", ec="gray"))
    ax.legend(handles, labels, loc="lower left", fontsize=9, frameon=False)
    fig.suptitle("AmbuLink – Missions hebdomadaires par zone : historique (données fictives) et prévision",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(DOSSIER_FIGURES / "previsions_par_zone.png", dpi=150)
    plt.close(fig)


def figure_journaliere(pred_jour: pd.DataFrame, debut):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(pred_jour.to_numpy(), cmap="Blues", aspect="auto")
    ax.set_xticks(range(7), [f"{JOURS_SEMAINE[i]}\n{(debut + pd.Timedelta(days=i)):%d/%m}" for i in range(7)])
    ax.set_yticks(range(len(pred_jour)), pred_jour.index)
    for i in range(pred_jour.shape[0]):
        for j in range(7):
            v = pred_jour.iat[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                    color="white" if v > pred_jour.to_numpy().max() * .6 else "black")
    ax.set_title("Prévision du nombre de missions par jour et par zone")
    fig.colorbar(im, ax=ax, label="Missions / jour")
    fig.tight_layout()
    fig.savefig(DOSSIER_FIGURES / "previsions_journalieres.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------------
def main():
    DOSSIER_FIGURES.mkdir(exist_ok=True)
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    rng = np.random.default_rng(GRAINE)

    df = charger_missions()
    daily = comptes_journaliers(df)
    assert len(daily) % 7 == 0 and daily.index[0].dayofweek == 0, "attendu : semaines pleines Lun-Dim"
    print(f"{len(df)} missions, {len(daily)} jours, {daily.shape[1]} zones")

    # --- Backtest ---
    bt = backtest(daily, rng)
    par_zone, global_ = resumer(bt)
    bt.to_csv(DOSSIER_RESULTATS / "backtest_detail.csv", index=False)
    par_zone.round(1).to_csv(DOSSIER_RESULTATS / "backtest_mae_par_zone.csv")
    global_.round(2).to_csv(DOSSIER_RESULTATS / "backtest_resume.csv")
    print("\n=== Backtest : 5 semaines test x 5 zones = 25 prévisions par méthode ===")
    print(global_.round(2).to_string())
    print("\nMAE par zone (missions/semaine) :")
    print(par_zone.round(1).to_string())
    figure_comparaison(par_zone, global_)

    # --- Prévision finale ---
    debut = daily.index[-1] + pd.Timedelta(days=1)
    futurs = pd.date_range(debut, periods=7, freq="D")
    lignes, jour_zone, tirages_tot = [], {}, 0
    for zone in daily.columns:
        pred, tirages = prevoir(METHODE_FINALE, daily[zone], futurs, rng)
        bas, haut = intervalle(tirages)
        controle, _ = prevoir("moy4", daily[zone], futurs, rng)
        lignes.append(dict(zone=zone, semaine_debut=debut.date(), prevision=pred.sum(),
                           bas=bas, haut=haut, controle_moy4=controle.sum()))
        jour_zone[zone] = pred
        tirages_tot = tirages_tot + tirages           # zones supposées indépendantes
    prev = pd.DataFrame(lignes).set_index("zone")
    tot_bas, tot_haut = intervalle(tirages_tot)
    total = (prev["prevision"].sum(), tot_bas, tot_haut)
    prev.attrs["total"] = total

    sortie = prev.round(1).reset_index()
    sortie.loc[len(sortie)] = ["TOTAL", debut.date(), round(total[0], 1), round(total[1], 1),
                               round(total[2], 1), round(prev["controle_moy4"].sum(), 1)]
    sortie.to_csv(DOSSIER_RESULTATS / "previsions_semaine_suivante.csv", index=False)
    pred_jour = pd.DataFrame(jour_zone, index=futurs).T
    pred_jour.columns = [d.strftime("%Y-%m-%d") for d in futurs]
    pred_jour.round(1).to_csv(DOSSIER_RESULTATS / "previsions_journalieres.csv")

    print(f"\n=== Prévision {debut:%d/%m/%Y} -> {futurs[-1]:%d/%m/%Y} ({METHODES[METHODE_FINALE]}) ===")
    print(sortie.to_string(index=False))

    # totaux hebdomadaires, étiquetés par le lundi de chaque semaine
    hebdo = daily.groupby(daily.index.to_period("W-SUN").start_time).sum()
    figure_previsions(hebdo, prev, debut)
    figure_journaliere(pred_jour.set_axis(range(7), axis=1), debut)


if __name__ == "__main__":
    main()
