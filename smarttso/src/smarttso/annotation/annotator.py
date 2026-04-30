"""Annotateur multi-LLM avec consensus pour fiabilité maximale.

Architecture professionnelle utilisée par les équipes ML :
- Multi-LLM consensus (Groq + Cerebras + OpenRouter)
- Pondération par confiance déclarée
- Détection des cas litigieux pour revue humaine
- Logging complet pour audit
"""

from __future__ import annotations

import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from smarttso.annotation.llm_client import (
    LLMClient,
    LLMClientFactory,
    LLMResponse,
)
from smarttso.annotation.prompts import SYSTEM_PROMPT, build_user_prompt
from smarttso.core.schemas import (
    ConsensusResult,
    LLMAnnotation,
    LLMProvider,
    TicketClass,
    TicketFeatures,
    TicketSubType,
)

logger = logging.getLogger(__name__)


# =============================================================================
# ANNOTATEUR SIMPLE (un seul LLM)
# =============================================================================


class SingleLLMAnnotator:
    """Annotateur avec un seul LLM."""

    def __init__(self, client: Optional[LLMClient] = None):
        self.client = client or LLMClientFactory.create_default()

    def annotate(self, features: TicketFeatures) -> LLMAnnotation:
        """Annote un ticket et retourne le résultat structuré."""
        user_prompt = build_user_prompt(features)
        response = self.client.chat(
            system=SYSTEM_PROMPT,
            user=user_prompt,
            json_mode=True,
            temperature=0.1,
            max_tokens=500,
        )

        return self._parse_response(features.ticket_id, response)

    def _parse_response(self, ticket_id: str, response: LLMResponse) -> LLMAnnotation:
        """Parse la réponse du LLM en LLMAnnotation."""
        if response.error or not response.parsed_json:
            # Fallback en cas d'erreur
            return LLMAnnotation(
                ticket_id=ticket_id,
                classe=TicketClass.CONSULTANT,
                sous_type=TicketSubType.CONSULTANT,
                confiance=0.0,
                raison="Erreur parsing LLM",
                criteres_declencheurs=[],
                provider=response.provider,
                model_name=response.model,
                latency_ms=response.latency_ms,
                cost_usd=response.cost_usd,
                error=response.error or "JSON parsing failed",
            )

        data = response.parsed_json

        # Validation et nettoyage
        classe_str = str(data.get("classe", "CONSULTANT")).upper()
        sous_type_str = str(data.get("sous_type", classe_str)).upper()

        try:
            classe = TicketClass(classe_str)
        except ValueError:
            classe = TicketClass.CONSULTANT

        try:
            sous_type = TicketSubType(sous_type_str)
        except ValueError:
            sous_type = TicketSubType.CONSULTANT

        # Cohérence : sous-type doit matcher la classe
        if classe == TicketClass.SVT and sous_type != TicketSubType.SVT:
            sous_type = TicketSubType.SVT
        elif classe == TicketClass.CONSULTANT and sous_type != TicketSubType.CONSULTANT:
            sous_type = TicketSubType.CONSULTANT
        elif classe == TicketClass.M_SURVEY:
            valid_msv = [
                TicketSubType.M_SURVEY_OI,
                TicketSubType.M_SURVEY_TP,
                TicketSubType.M_SURVEY_AGIR,
                TicketSubType.M_SURVEY_CABL,
            ]
            if sous_type not in valid_msv:
                sous_type = TicketSubType.M_SURVEY_OI  # Default

        confiance = float(data.get("confiance", 0.5))
        confiance = max(0.0, min(1.0, confiance))  # Clamp [0, 1]

        criteres = data.get("criteres_declencheurs", [])
        if not isinstance(criteres, list):
            criteres = []
        criteres = [str(c) for c in criteres]

        return LLMAnnotation(
            ticket_id=ticket_id,
            classe=classe,
            sous_type=sous_type,
            confiance=confiance,
            raison=str(data.get("raison", "")),
            criteres_declencheurs=criteres,
            provider=response.provider,
            model_name=response.model,
            latency_ms=response.latency_ms,
            cost_usd=response.cost_usd,
        )

    def annotate_batch(
        self,
        tickets: list[TicketFeatures],
        max_workers: int = 4,
    ) -> list[LLMAnnotation]:
        """Annote un batch de tickets en parallèle."""
        results: list[LLMAnnotation] = [None] * len(tickets)  # type: ignore

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.annotate, ticket): i for i, ticket in enumerate(tickets)
            }
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    logger.error(f"Annotation failed for ticket {idx}: {e}")
                    results[idx] = LLMAnnotation(
                        ticket_id=tickets[idx].ticket_id,
                        classe=TicketClass.CONSULTANT,
                        sous_type=TicketSubType.CONSULTANT,
                        confiance=0.0,
                        provider=self.client.provider,
                        model_name=self.client.model,
                        error=str(e)[:200],
                    )

        return results


# =============================================================================
# ANNOTATEUR CONSENSUS MULTI-LLM
# =============================================================================


class ConsensusAnnotator:
    """Annotateur multi-LLM avec consensus.

    Stratégie :
    1. Interroger plusieurs LLMs en parallèle
    2. Comparer leurs réponses
    3. Voter par majorité pondérée par la confiance
    4. Flagger les cas de désaccord pour revue humaine

    C'est l'approche professionnelle : pas de single point of failure,
    qualité supérieure à un seul LLM.
    """

    def __init__(self, clients: Optional[list[LLMClient]] = None):
        if clients is None:
            clients = LLMClientFactory.create_consensus_clients()
        if not clients:
            raise RuntimeError("Aucun client LLM disponible pour consensus")

        self.annotators = [SingleLLMAnnotator(client) for client in clients]
        logger.info(
            f"Consensus annotator initialized with {len(clients)} providers: "
            f"{[c.provider.value for c in clients]}"
        )

    def annotate(self, features: TicketFeatures) -> ConsensusResult:
        """Annote un ticket via consensus multi-LLM."""
        # Annotations parallèles
        annotations: list[LLMAnnotation] = []
        with ThreadPoolExecutor(max_workers=len(self.annotators)) as executor:
            futures = {executor.submit(ann.annotate, features): i for i, ann in enumerate(self.annotators)}
            for future in as_completed(futures):
                try:
                    annotations.append(future.result())
                except Exception as e:
                    logger.warning(f"LLM annotation failed: {e}")

        # Filtrer les annotations en erreur
        valid_annotations = [a for a in annotations if a.error is None]
        if not valid_annotations:
            # Aucun LLM n'a réussi : fallback CONSULTANT
            return ConsensusResult(
                ticket_id=features.ticket_id,
                annotations=annotations,
                classe_finale=TicketClass.CONSULTANT,
                sous_type_final=TicketSubType.CONSULTANT,
                confiance_finale=0.0,
                nb_llms=len(annotations),
                nb_accord=0,
                accord_complet=False,
                needs_human_review=True,
            )

        # Vote pondéré par confiance pour la classe principale
        classe_finale, confiance_classe, nb_accord = self._vote_weighted(
            valid_annotations, "classe"
        )

        # Vote pour le sous-type (parmi ceux qui ont voté pour la classe finale)
        accord_classe = [a for a in valid_annotations if a.classe == classe_finale]
        if accord_classe:
            sous_type_finale, _, _ = self._vote_weighted(accord_classe, "sous_type")
        else:
            sous_type_finale = TicketSubType.CONSULTANT

        accord_complet = nb_accord == len(valid_annotations)

        # Critère revue humaine
        needs_review = (
            confiance_classe < 0.7
            or nb_accord < (len(valid_annotations) / 2 + 1)  # Pas de majorité absolue
            or len(valid_annotations) < 2
        )

        return ConsensusResult(
            ticket_id=features.ticket_id,
            annotations=annotations,
            classe_finale=classe_finale,
            sous_type_final=sous_type_finale,
            confiance_finale=confiance_classe,
            nb_llms=len(valid_annotations),
            nb_accord=nb_accord,
            accord_complet=accord_complet,
            needs_human_review=needs_review,
        )

    @staticmethod
    def _vote_weighted(annotations: list[LLMAnnotation], field: str) -> tuple:
        """Vote pondéré par confiance.

        Args:
            annotations: Liste d'annotations
            field: 'classe' ou 'sous_type'

        Returns:
            (valeur_gagnante, confiance_moyenne_du_groupe, nb_votes_groupe)
        """
        # Pondération : score = confiance déclarée
        scores: dict = {}
        groups: dict = {}

        for ann in annotations:
            value = getattr(ann, field)
            scores[value] = scores.get(value, 0.0) + ann.confiance
            groups.setdefault(value, []).append(ann)

        # Valeur gagnante
        best_value = max(scores.keys(), key=lambda v: scores[v])
        best_group = groups[best_value]

        # Confiance moyenne du groupe gagnant
        confiance_moy = sum(a.confiance for a in best_group) / len(best_group)

        return best_value, confiance_moy, len(best_group)

    def annotate_batch(
        self,
        tickets: list[TicketFeatures],
        max_workers: int = 2,
    ) -> list[ConsensusResult]:
        """Annote un batch de tickets via consensus."""
        results: list[ConsensusResult] = [None] * len(tickets)  # type: ignore

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self.annotate, ticket): i for i, ticket in enumerate(tickets)}

            from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeRemainingColumn

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total}"),
                TimeRemainingColumn(),
            ) as progress:
                task = progress.add_task(
                    f"Annotation consensus ({len(self.annotators)} LLMs)",
                    total=len(tickets),
                )
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        results[idx] = future.result()
                    except Exception as e:
                        logger.error(f"Consensus annotation failed for ticket {idx}: {e}")
                        results[idx] = self._error_result(tickets[idx].ticket_id, str(e))
                    progress.advance(task)

        return results

    @staticmethod
    def _error_result(ticket_id: str, error: str) -> ConsensusResult:
        return ConsensusResult(
            ticket_id=ticket_id,
            annotations=[],
            classe_finale=TicketClass.CONSULTANT,
            sous_type_final=TicketSubType.CONSULTANT,
            confiance_finale=0.0,
            nb_llms=0,
            nb_accord=0,
            accord_complet=False,
            needs_human_review=True,
        )
