"""Script CLI : échantillonnage stratifié pour annotation.

Usage :
    python -m smarttso.scripts.sample --input data/raw/tickets.parquet --n 5000
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click
import pandas as pd
from rich.console import Console
from rich.table import Table

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)

console = Console()


def heuristique_classe(row: pd.Series) -> str:
    """Heuristique pour stratification (pas pour labelliser !)."""
    if row.get("age_ticket_jours", 0) > 90:
        return "SVT_potentiel"
    if row.get("nb_roi", 0) >= 3 and row.get("nb_reiterations", 0) >= 2:
        return "SVT_potentiel"
    if row.get("has_derco", 0) or row.get("has_exf", 0):
        return "CONSULTANT_exclusion"
    if row.get("msv_oi_jours_depuis_sortie", 0) > 7:
        return "MSV_OI_potentiel"
    if row.get("flag_pritp1_actif", 0):
        return "MSV_TP_potentiel"
    if row.get("flag_snosu8_actif", 0):
        return "MSV_AGIR_potentiel"
    return "CONSULTANT_default"


def calculer_complexite(row: pd.Series) -> int:
    """Score de complexité 0-3."""
    score = 0
    if row.get("nb_commentaires", 0) > 100:
        score += 1
    if row.get("nb_changements_entite", 0) > 3:
        score += 1
    if row.get("age_ticket_jours", 0) > 30:
        score += 1
    return score


@click.command()
@click.option("--input", "-i", "input_path", required=True, type=click.Path(exists=True),
              help="Fichier parquet d'entrée")
@click.option("--output", "-o", "output_path", required=True, type=click.Path(),
              help="Fichier parquet de sortie")
@click.option("--n-samples", "-n", default=5000, help="Nombre de tickets à échantillonner")
@click.option("--seed", default=42, help="Seed pour reproductibilité")
def main(input_path: str, output_path: str, n_samples: int, seed: int) -> None:
    """Échantillonnage stratifié intelligent pour annotation LLM."""
    console.rule("[bold blue]Échantillonnage stratifié SmartTSO")

    # Chargement
    console.print(f"[yellow]Chargement[/yellow] {input_path}")
    df = pd.read_parquet(input_path)
    console.print(f"  {len(df):,} tickets chargés")

    # Heuristiques
    console.print("[yellow]Calcul heuristiques de stratification...[/yellow]")
    df["_classe_pot"] = df.apply(heuristique_classe, axis=1)
    df["_complexite"] = df.apply(calculer_complexite, axis=1)

    # Distribution
    table = Table(title="Distribution des classes potentielles")
    table.add_column("Classe potentielle", style="cyan")
    table.add_column("Nombre", justify="right", style="green")
    table.add_column("%", justify="right")

    for cls, n in df["_classe_pot"].value_counts().items():
        pct = n / len(df) * 100
        table.add_row(str(cls), f"{n:,}", f"{pct:.1f}%")
    console.print(table)

    # Échantillonnage
    classes_pot = df["_classe_pot"].unique()
    n_per_class = n_samples // len(classes_pot)

    console.print(f"\n[yellow]Sélection de ~{n_per_class} tickets par classe...[/yellow]")
    samples = []
    for cls in classes_pot:
        df_cls = df[df["_classe_pot"] == cls]
        n_take = min(n_per_class, len(df_cls))

        # Stratification secondaire par complexité
        sub_samples = []
        for cmpx in [0, 1, 2, 3]:
            df_sub = df_cls[df_cls["_complexite"] == cmpx]
            if len(df_sub) == 0:
                continue
            n_sub = max(1, n_take // 4)
            n_sub = min(n_sub, len(df_sub))
            sub_samples.append(df_sub.sample(n_sub, random_state=seed))

        if sub_samples:
            sample_cls = pd.concat(sub_samples).head(n_take)
            samples.append(sample_cls)

    df_sample = pd.concat(samples).reset_index(drop=True)
    df_sample = df_sample.sample(frac=1, random_state=seed).reset_index(drop=True)
    df_sample = df_sample.drop(columns=["_classe_pot", "_complexite"])

    # Sauvegarde
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df_sample.to_parquet(output_path, compression="snappy", index=False)

    console.print(f"\n[green]✓ Échantillon sauvegardé[/green] : {output_path}")
    console.print(f"  {len(df_sample):,} tickets")
    console.print(f"  Âge moyen : {df_sample['age_ticket_jours'].mean():.0f} jours")
    console.print(f"  Commentaires moy. : {df_sample['nb_commentaires'].mean():.0f}")


if __name__ == "__main__":
    main()
