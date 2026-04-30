"""Script CLI : annotation des tickets via LLM (single ou consensus).

Usage :
    # Test rapide single LLM
    python -m smarttso.scripts.annotate --input data.parquet --strategy single --sample 50

    # Annotation complète multi-LLM consensus
    python -m smarttso.scripts.annotate --input data.parquet --strategy consensus
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import click
import pandas as pd
from rich.console import Console
from rich.table import Table

from smarttso.annotation.annotator import ConsensusAnnotator, SingleLLMAnnotator
from smarttso.annotation.llm_client import LLMClientFactory
from smarttso.core.schemas import TicketFeatures

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

console = Console()


def load_tickets(input_path: str, sample: int | None = None) -> list[TicketFeatures]:
    """Charge les tickets depuis un parquet et les valide via Pydantic."""
    df = pd.read_parquet(input_path)
    if sample:
        df = df.head(sample)

    tickets = []
    for _, row in df.iterrows():
        try:
            ticket = TicketFeatures(**row.to_dict())
            tickets.append(ticket)
        except Exception as e:
            logger.warning(f"Skipping invalid ticket: {e}")
    return tickets


@click.command()
@click.option("--input", "-i", "input_path", required=True, type=click.Path(exists=True))
@click.option("--output", "-o", "output_path", required=True, type=click.Path())
@click.option("--strategy", default="consensus", type=click.Choice(["single", "consensus"]))
@click.option("--sample", default=None, type=int, help="Limiter à N tickets")
@click.option("--workers", default=4, type=int, help="Workers parallèles")
@click.option("--provider", default=None, help="Provider LLM (groq, cerebras, openrouter, mistral)")
def main(
    input_path: str,
    output_path: str,
    strategy: str,
    sample: int | None,
    workers: int,
    provider: str | None,
) -> None:
    """Annotation LLM des tickets TSO."""
    console.rule(f"[bold blue]Annotation LLM SmartTSO ({strategy})")

    # Vérifier les providers disponibles
    available = LLMClientFactory.get_available_providers()
    if not available:
        console.print("[red]✗ Aucun provider LLM configuré ![/red]")
        console.print("  Définir au moins une clé API dans .env :")
        console.print("    GROQ_API_KEY=gsk_...")
        console.print("    CEREBRAS_API_KEY=csk-...")
        console.print("    OPENROUTER_API_KEY=sk-or-...")
        return

    console.print(f"[green]✓ Providers disponibles[/green] : {[p.value for p in available]}")

    # Chargement
    console.print(f"\n[yellow]Chargement[/yellow] {input_path}")
    tickets = load_tickets(input_path, sample)
    console.print(f"  {len(tickets):,} tickets valides")

    # Annotateur
    if strategy == "consensus":
        annotator = ConsensusAnnotator()
        console.print(f"  Stratégie : Consensus multi-LLM ({annotator.annotators[0].client.provider.value} + {len(annotator.annotators)-1} autres)")
    else:
        from smarttso.core.schemas import LLMProvider
        if provider:
            client = annotator_client = LLMClientFactory().create_default()
        annotator = SingleLLMAnnotator()
        console.print(f"  Stratégie : Single LLM ({annotator.client.provider.value} - {annotator.client.model})")

    # Annotation
    console.print(f"\n[yellow]Annotation en cours...[/yellow]")
    t0 = time.time()

    if strategy == "consensus":
        results = annotator.annotate_batch(tickets, max_workers=workers)
        records = []
        for ticket, result in zip(tickets, results, strict=True):
            records.append({
                "ticket_id": ticket.ticket_id,
                "classe": result.classe_finale.value,
                "sous_type": result.sous_type_final.value,
                "confiance": result.confiance_finale,
                "nb_llms": result.nb_llms,
                "nb_accord": result.nb_accord,
                "accord_complet": result.accord_complet,
                "needs_human_review": result.needs_human_review,
                "raisons": json.dumps(
                    [{"provider": a.provider.value, "raison": a.raison} for a in result.annotations]
                ),
            })
    else:
        results = annotator.annotate_batch(tickets, max_workers=workers)
        records = [
            {
                "ticket_id": r.ticket_id,
                "classe": r.classe.value,
                "sous_type": r.sous_type.value,
                "confiance": r.confiance,
                "raison": r.raison,
                "criteres": json.dumps(r.criteres_declencheurs),
                "provider": r.provider.value,
                "model": r.model_name,
                "latency_ms": r.latency_ms,
                "error": r.error,
            }
            for r in results
        ]

    elapsed = time.time() - t0

    # DataFrame de résultats
    df_results = pd.DataFrame(records)

    # Merge avec données originales
    df_orig = pd.read_parquet(input_path)
    if sample:
        df_orig = df_orig.head(sample)
    df_final = df_orig.merge(df_results, on="ticket_id", how="left")

    # Sauvegarde
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df_final.to_parquet(output_path, compression="snappy", index=False)

    # Stats
    console.print(f"\n[green]✓ Annotation terminée en {elapsed:.0f}s[/green]")
    console.print(f"  Throughput : {len(tickets) / elapsed:.1f} tickets/sec")

    table = Table(title="Distribution des classes")
    table.add_column("Classe", style="cyan")
    table.add_column("Nombre", justify="right", style="green")
    table.add_column("%", justify="right")

    for cls, n in df_results["classe"].value_counts().items():
        pct = n / len(df_results) * 100
        table.add_row(str(cls), f"{n:,}", f"{pct:.1f}%")
    console.print(table)

    if strategy == "consensus":
        n_review = df_results["needs_human_review"].sum()
        console.print(f"\n[yellow]Tickets nécessitant revue humaine : {n_review} ({n_review/len(df_results)*100:.1f}%)[/yellow]")
        n_accord = df_results["accord_complet"].sum()
        console.print(f"[green]Tickets avec accord complet : {n_accord} ({n_accord/len(df_results)*100:.1f}%)[/green]")

    console.print(f"\n[blue]→ Résultats : {output_path}[/blue]")


if __name__ == "__main__":
    main()
