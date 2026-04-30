"""Tests unitaires pour les règles métier TSO."""

from __future__ import annotations

import pytest

from smarttso.core.rules import (
    classifier_par_regles,
    detecter_exclusions,
    detecter_msurvey_oi,
    detecter_msurvey_tp,
    detecter_svt,
)
from smarttso.core.schemas import TicketClass, TicketFeatures, TicketSubType


def make_ticket(**kwargs) -> TicketFeatures:
    """Helper pour créer un ticket de test."""
    defaults = {
        "ticket_id": "TEST001",
        "age_ticket_jours": 10,
        "nb_commentaires": 50,
        "nb_roi": 0,
        "nb_reiterations": 0,
        "nb_sorties_oi": 0,
        "nb_sorties_oi_sans_reponse": 0,
        "msv_oi_jours_depuis_sortie": 0,
        "msv_oi_dpr_non_depassee": 0,
        "flag_pritp1_actif": 0,
        "flag_snosu8_actif": 0,
        "has_derco": 0,
        "has_exf": 0,
        "texte_debut": "",
        "texte_fin": "",
    }
    defaults.update(kwargs)
    return TicketFeatures(**defaults)


# =============================================================================
# Tests EXCLUSIONS
# =============================================================================


class TestExclusions:
    def test_no_exclusion(self) -> None:
        ticket = make_ticket()
        is_excluded, reasons = detecter_exclusions(ticket)
        assert not is_excluded
        assert reasons == []

    def test_derco_exclusion(self) -> None:
        ticket = make_ticket(has_derco=1)
        is_excluded, reasons = detecter_exclusions(ticket)
        assert is_excluded
        assert "DERCO_actif" in reasons

    def test_exf_exclusion(self) -> None:
        ticket = make_ticket(has_exf=1)
        is_excluded, reasons = detecter_exclusions(ticket)
        assert is_excluded
        assert "EXF_en_cours" in reasons

    def test_route_occupee_in_text(self) -> None:
        ticket = make_ticket(texte_debut="Bonjour, route occupée SFR détectée")
        is_excluded, reasons = detecter_exclusions(ticket)
        assert is_excluded
        assert any("ROUTE_OCCUPEE" in r for r in reasons)


# =============================================================================
# Tests SVT
# =============================================================================


class TestSVT:
    def test_no_svt(self) -> None:
        ticket = make_ticket(age_ticket_jours=30, nb_roi=1)
        is_svt, _, _ = detecter_svt(ticket)
        assert not is_svt

    def test_svt_instance_longue(self) -> None:
        ticket = make_ticket(age_ticket_jours=120)
        is_svt, criteres, score = detecter_svt(ticket)
        assert is_svt
        assert any("INSTANCE_LONGUE" in c for c in criteres)

    def test_svt_multi_reiterant(self) -> None:
        ticket = make_ticket(age_ticket_jours=60, nb_roi=4, nb_reiterations=3)
        is_svt, criteres, _ = detecter_svt(ticket)
        assert is_svt
        assert any("MULTI_REITERANT" in c for c in criteres)

    def test_svt_high_confidence_combined(self) -> None:
        ticket = make_ticket(
            age_ticket_jours=120,
            nb_roi=5,
            nb_reiterations=3,
            nb_changements_entite=6,
        )
        _, _, score = detecter_svt(ticket)
        assert score >= 0.8


# =============================================================================
# Tests M_SURVEY_OI
# =============================================================================


class TestMSurveyOI:
    def test_dpr_active_blocks_msv(self) -> None:
        """Si DPR active et non dépassée → PAS de M_SURVEY."""
        ticket = make_ticket(
            msv_oi_jours_depuis_sortie=15,
            msv_oi_dpr_non_depassee=1,
        )
        is_msv, _, _ = detecter_msurvey_oi(ticket)
        assert not is_msv

    def test_sortie_oi_sans_retour(self) -> None:
        ticket = make_ticket(
            msv_oi_jours_depuis_sortie=10,
            nb_sorties_oi=1,
            msv_oi_dpr_non_depassee=0,
        )
        is_msv, criteres, _ = detecter_msurvey_oi(ticket)
        assert is_msv
        assert any("SORTIE_OI_SANS_RETOUR" in c for c in criteres)

    def test_no_msv_recent_sortie(self) -> None:
        ticket = make_ticket(msv_oi_jours_depuis_sortie=3)
        is_msv, _, _ = detecter_msurvey_oi(ticket)
        assert not is_msv


# =============================================================================
# Tests classification complète
# =============================================================================


class TestFullClassification:
    def test_consultant_default(self) -> None:
        """Ticket récent normal → CONSULTANT."""
        ticket = make_ticket(age_ticket_jours=3, nb_commentaires=10)
        classe, sous_type, _, _ = classifier_par_regles(ticket)
        assert classe == TicketClass.CONSULTANT
        assert sous_type == TicketSubType.CONSULTANT

    def test_priority_exclusion_over_svt(self) -> None:
        """Une exclusion bat SVT en priorité."""
        ticket = make_ticket(
            age_ticket_jours=120,  # Devrait être SVT
            has_derco=1,  # Mais DERCO actif
        )
        classe, _, _, criteres = classifier_par_regles(ticket)
        assert classe == TicketClass.CONSULTANT
        assert "DERCO_actif" in criteres

    def test_svt_priority_over_msv(self) -> None:
        """SVT bat M_SURVEY en priorité."""
        ticket = make_ticket(
            age_ticket_jours=120,  # SVT critère
            msv_oi_jours_depuis_sortie=15,  # MSV critère aussi
        )
        classe, _, _, _ = classifier_par_regles(ticket)
        assert classe == TicketClass.SVT


@pytest.mark.parametrize("ticket_kwargs,expected_class", [
    ({"has_derco": 1}, TicketClass.CONSULTANT),
    ({"has_exf": 1}, TicketClass.CONSULTANT),
    ({"age_ticket_jours": 120}, TicketClass.SVT),
    ({"age_ticket_jours": 10, "msv_oi_jours_depuis_sortie": 15}, TicketClass.M_SURVEY),
    ({"age_ticket_jours": 5}, TicketClass.CONSULTANT),
])
def test_classification_cases(ticket_kwargs: dict, expected_class: TicketClass) -> None:
    """Tests paramétrés des cas de classification."""
    ticket = make_ticket(**ticket_kwargs)
    classe, _, _, _ = classifier_par_regles(ticket)
    assert classe == expected_class
