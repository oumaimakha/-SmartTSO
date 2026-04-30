"""Règles métier TSO encodées en Python.

Ces règles sont la source de vérité utilisée à la fois pour :
- Le prompt LLM (annotation Phase 1)
- Le fallback déterministe en production (si modèle échoue)
- La validation manuelle des annotations
"""

from __future__ import annotations

from .schemas import TicketClass, TicketFeatures, TicketSubType


# =============================================================================
# CONSTANTES MÉTIER
# =============================================================================

# Seuils SVT
SVT_INSTANCE_LONGUE_JOURS = 90
SVT_NB_ROI_MIN = 3
SVT_NB_REITERATIONS_MIN = 2

# Seuils M_SURVEY
MSV_OI_JOURS_SANS_RETOUR = 7
MSV_OI_DPR_DEPASSEMENT_MAX = 3
MSV_TP_JOURS_INACTIF = 3
MSV_AGIR_JOURS_SANS_REF = 3
MSV_CABL_JOURS_ACTIVATION = 7

# Mots-clés pour exclusions
KEYWORDS_ROUTE_OCCUPEE = [
    "route occupée sfr",
    "xp fibre",
    "route occupee xp",
    "sfr xp fibre",
]
KEYWORDS_OWF = ["owf cegp", "cellule escalade owf", "achat cegp"]
KEYWORDS_DERCO = ["derco", "derpo", "dérangement collectif", "derangement collectif"]
KEYWORDS_EXF_EN_COURS = ["expertise en cours", "exf en cours"]


# =============================================================================
# DÉTECTION D'EXCLUSIONS (Priorité 1)
# =============================================================================


def detecter_exclusions(features: TicketFeatures) -> tuple[bool, list[str]]:
    """Détecte les exclusions globales → toujours CONSULTANT.

    Returns:
        (est_exclu, liste_des_raisons)
    """
    raisons = []
    texte_complet = f"{features.texte_debut} {features.texte_fin}".lower()

    if features.has_derco:
        raisons.append("DERCO_actif")
    if features.has_exf:
        raisons.append("EXF_en_cours")

    for kw in KEYWORDS_ROUTE_OCCUPEE:
        if kw in texte_complet:
            raisons.append(f"ROUTE_OCCUPEE: {kw}")
            break

    for kw in KEYWORDS_OWF:
        if kw in texte_complet:
            raisons.append(f"OWF: {kw}")
            break

    return len(raisons) > 0, raisons


# =============================================================================
# DÉTECTION SVT (Priorité 2)
# =============================================================================


def detecter_svt(features: TicketFeatures) -> tuple[bool, list[str], float]:
    """Détecte si le ticket est candidat SVT.

    Returns:
        (est_svt, criteres_declencheurs, score_confiance)
    """
    criteres = []
    score = 0.0

    # Critère 1 : Instance longue
    if features.age_ticket_jours > SVT_INSTANCE_LONGUE_JOURS:
        criteres.append(f"INSTANCE_LONGUE_{features.age_ticket_jours}j")
        score += 0.5

    # Critère 2 : Multi-réitérant + multi-interventions
    if features.nb_roi >= SVT_NB_ROI_MIN and features.nb_reiterations >= SVT_NB_REITERATIONS_MIN:
        criteres.append(f"MULTI_REITERANT_{features.nb_reiterations}_ROI_{features.nb_roi}")
        score += 0.5

    # Critère 3 : Beaucoup de changements d'entité
    if features.nb_changements_entite >= 5:
        criteres.append(f"NB_CHANGEMENTS_ENTITE_{features.nb_changements_entite}")
        score += 0.3

    # Critère 4 : Sorties OI multiples sans retour
    if features.nb_sorties_oi_sans_reponse >= 3:
        criteres.append(f"SORTIES_OI_SANS_RETOUR_{features.nb_sorties_oi_sans_reponse}")
        score += 0.3

    est_svt = len(criteres) >= 1 and score >= 0.4
    return est_svt, criteres, min(score, 1.0)


# =============================================================================
# DÉTECTION M_SURVEY (Priorité 3)
# =============================================================================


def detecter_msurvey_oi(features: TicketFeatures) -> tuple[bool, list[str], float]:
    """Détecte si escalade M_SURVEY OI nécessaire.

    Règles métier officielles (Guide PILTSO V4) :
    - Sortie OI > 7j sans retour
    - DPR dépassée > 3j
    - OI actif > 15j sans DPR
    """
    criteres = []
    score = 0.0

    # IMPORTANT : si DPR active et non dépassée → PAS de M_SURVEY
    if features.msv_oi_dpr_non_depassee:
        return False, ["DPR_active_non_depassee"], 0.0

    # Critère principal : sortie OI > 7j
    if features.msv_oi_jours_depuis_sortie >= MSV_OI_JOURS_SANS_RETOUR:
        criteres.append(f"SORTIE_OI_SANS_RETOUR_{features.msv_oi_jours_depuis_sortie}j")
        score += 0.6

    # Bonus : sorties multiples sans réponse
    if features.nb_sorties_oi_sans_reponse >= 2:
        criteres.append(f"SORTIES_OI_MULTIPLES_{features.nb_sorties_oi_sans_reponse}")
        score += 0.2

    # Bonus : ticket ancien
    if features.age_ticket_jours > 15 and features.nb_sorties_oi > 0:
        criteres.append(f"OI_ACTIF_LONG_{features.age_ticket_jours}j")
        score += 0.2

    est_msv_oi = len(criteres) >= 1 and score >= 0.5
    return est_msv_oi, criteres, min(score, 1.0)


def detecter_msurvey_tp(features: TicketFeatures) -> tuple[bool, list[str], float]:
    """Détecte si escalade M_SURVEY TP nécessaire."""
    criteres = []
    score = 0.0

    if features.flag_pritp1_actif:
        # On vérifie aussi le délai si disponible
        criteres.append("PRITP1_ACTIF")
        score += 0.5

    texte = f"{features.texte_debut} {features.texte_fin}".lower()
    if "koipsite" in texte or "ko ipsite" in texte:
        criteres.append("KOIPSITE_DETECTE")
        score += 0.5

    est_msv_tp = len(criteres) >= 1 and score >= 0.5
    return est_msv_tp, criteres, min(score, 1.0)


def detecter_msurvey_agir(features: TicketFeatures) -> tuple[bool, list[str], float]:
    """Détecte si escalade M_SURVEY AGIR nécessaire."""
    criteres = []
    score = 0.0

    if features.flag_snosu8_actif and features.age_ticket_jours > MSV_AGIR_JOURS_SANS_REF:
        criteres.append("SNOSU8_ACTIF_SANS_REF")
        score += 0.6

    if features.nb_tso > 0 and features.nb_sorties_oi == 0:
        if features.age_ticket_jours > 2:
            criteres.append("CLOTURE_TSO_SANS_REACTIVATION")
            score += 0.4

    est_msv_agir = len(criteres) >= 1 and score >= 0.5
    return est_msv_agir, criteres, min(score, 1.0)


# =============================================================================
# CLASSIFICATION COMPLÈTE (FALLBACK DÉTERMINISTE)
# =============================================================================


def classifier_par_regles(
    features: TicketFeatures,
) -> tuple[TicketClass, TicketSubType, float, list[str]]:
    """Classification déterministe par règles métier.

    Utilisée comme fallback si le modèle ML échoue.

    Returns:
        (classe, sous_type, confiance, criteres_declencheurs)
    """
    # Priorité 1 : Exclusions
    est_exclu, raisons_excl = detecter_exclusions(features)
    if est_exclu:
        return TicketClass.CONSULTANT, TicketSubType.CONSULTANT, 0.95, raisons_excl

    # Priorité 2 : SVT
    est_svt, criteres_svt, score_svt = detecter_svt(features)
    if est_svt:
        return TicketClass.SVT, TicketSubType.SVT, score_svt, criteres_svt

    # Priorité 3 : M_SURVEY (par sous-type)
    est_msv_oi, criteres_oi, score_oi = detecter_msurvey_oi(features)
    est_msv_tp, criteres_tp, score_tp = detecter_msurvey_tp(features)
    est_msv_agir, criteres_agir, score_agir = detecter_msurvey_agir(features)

    candidates = []
    if est_msv_oi:
        candidates.append((score_oi, TicketSubType.M_SURVEY_OI, criteres_oi))
    if est_msv_tp:
        candidates.append((score_tp, TicketSubType.M_SURVEY_TP, criteres_tp))
    if est_msv_agir:
        candidates.append((score_agir, TicketSubType.M_SURVEY_AGIR, criteres_agir))

    if candidates:
        candidates.sort(reverse=True, key=lambda x: x[0])
        score, sous_type, criteres = candidates[0]
        return TicketClass.M_SURVEY, sous_type, score, criteres

    # Priorité 4 : Défaut → CONSULTANT
    return (
        TicketClass.CONSULTANT,
        TicketSubType.CONSULTANT,
        0.5,
        ["DEFAULT_CONSULTANT"],
    )
