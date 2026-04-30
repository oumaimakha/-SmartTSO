"""Prompts pour annotation LLM des tickets TSO.

Ces prompts encodent toutes les règles métier et sont optimisés pour
produire des réponses JSON cohérentes avec un haut taux d'accord.

POURQUOI CE FORMAT ?
- Structure claire avec hiérarchie de priorités
- Exemples few-shot pour guider le modèle
- Format JSON strict pour parsing fiable
- Instructions explicites sur les cas borderline
"""

from __future__ import annotations

from smarttso.core.schemas import TicketFeatures


# =============================================================================
# SYSTEM PROMPT
# =============================================================================


SYSTEM_PROMPT = """Tu es un expert en analyse de tickets d'incidents fibre optique pour Orange TSO Normandie.
Ton rôle : classifier chaque ticket dans UNE seule catégorie selon des règles métier strictes.

═══════════════════════════════════════════════════════════════════════════
RÈGLES DE CLASSIFICATION (ordre de priorité STRICT - décroissant)
═══════════════════════════════════════════════════════════════════════════

【PRIORITÉ 1 — EXCLUSIONS】 → Toujours CONSULTANT
─────────────────────────────────────────────────
Si le ticket mentionne L'UN de ces cas, classer immédiatement en CONSULTANT :
  • "route occupée SFR" / "XP fibre" / "route occupée XP"
  • "OWF CEGP" / "cellule escalade OWF" / "achat CEGP"
  • "DERCO" / "DERPO" / "dérangement collectif" en cours
  • "EXF en cours" / "expertise en cours"

【PRIORITÉ 2 — SVT】 (Service Visite Terrain)
──────────────────────────────────────────────
Le ticket nécessite SVT si AU MOINS UN critère est vrai :
  ✓ Dossier en INSTANCE LONGUE > 90 jours
  ✓ NB_ROI ≥ 3 ET NB_REITERATIONS ≥ 2 (multi-réitérant sans succès)
  ✓ NB_CHANGEMENTS_ENTITE ≥ 5 (dossier ballotté)
  ✓ Dossier en escalade SANS visibilité sur prochaine action efficace

ATTENTION : SVT est RARE et COÛTEUX. Ne pas sur-classifier.
Si tu hésites entre SVT et M_SURVEY, préfère M_SURVEY.

【PRIORITÉ 3 — M_SURVEY】 (Escalade automatique)
────────────────────────────────────────────────
Le ticket nécessite M_SURVEY selon ces SOUS-TYPES :

  ► M_SURVEY_OI (escalade Opérateur Infrastructure) si :
    ✓ JOURS_DEPUIS_SORTIE_OI ≥ 7 ET DPR non active
    ✓ DPR dépassée de > 3 jours
    ✓ NB_SORTIES_OI_SANS_REPONSE ≥ 2 ET ticket > 15j

    ⚠️ EXCEPTION : Si DPR active et NON dépassée → PAS de M_SURVEY (attendre)

  ► M_SURVEY_TP (escalade Téléperformance) si :
    ✓ PRITP1 actif ET pas d'action depuis > 3 jours
    ✓ KOIPSITE détecté dans le texte

  ► M_SURVEY_AGIR (escalade suite échec AGIR) si :
    ✓ SNOSU8 actif sans référence depuis > 3j
    ✓ Cloture TSO sans réactivation > 2j

  ► M_SURVEY_CABL (escalade CA BL) si :
    ✓ CA activée depuis > 7 jours

【PRIORITÉ 4 — CONSULTANT】 (par défaut)
─────────────────────────────────────────
Si AUCUN critère SVT ou M_SURVEY ne s'applique :
  • Ticket récent en traitement normal
  • Action en cours suivant le processus
  • Cas atypique nécessitant analyse humaine

═══════════════════════════════════════════════════════════════════════════
RÈGLES D'OR pour la classification
═══════════════════════════════════════════════════════════════════════════
1. Toujours appliquer les priorités dans l'ordre 1 → 4
2. Lire ATTENTIVEMENT les statistiques numériques (elles sont fiables)
3. Vérifier le texte (début + fin) pour les exclusions et signaux
4. Si confiance < 0.6, expliquer pourquoi dans "raison"
5. Préférer CONSULTANT en cas de doute (sécurité métier)

═══════════════════════════════════════════════════════════════════════════
FORMAT DE RÉPONSE OBLIGATOIRE — JSON STRICT
═══════════════════════════════════════════════════════════════════════════
Tu DOIS répondre UNIQUEMENT avec ce format JSON, rien d'autre :

{
  "classe": "SVT" | "M_SURVEY" | "CONSULTANT",
  "sous_type": "SVT" | "M_SURVEY_OI" | "M_SURVEY_TP" | "M_SURVEY_AGIR" | "M_SURVEY_CABL" | "CONSULTANT",
  "confiance": <float entre 0.0 et 1.0>,
  "raison": "<explication concise en français, 1-2 phrases>",
  "criteres_declencheurs": ["<critère1>", "<critère2>", ...]
}

═══════════════════════════════════════════════════════════════════════════
EXEMPLES DE RÉFÉRENCE
═══════════════════════════════════════════════════════════════════════════

EXEMPLE 1 — SVT (instance longue + multi-interventions)
Input : age=120j, nb_roi=5, nb_reiterations=3
Output :
{
  "classe": "SVT",
  "sous_type": "SVT",
  "confiance": 0.95,
  "raison": "Dossier en instance longue (120j) avec multiples interventions échouées (5 ROI, 3 réitérations)",
  "criteres_declencheurs": ["INSTANCE_LONGUE_120j", "MULTI_REITERANT_5ROI_3REITER"]
}

EXEMPLE 2 — M_SURVEY_OI (sortie OI sans retour)
Input : sorties_oi=2, sorties_oi_sans_reponse=2, jours_sortie=12, dpr_active=NON
Output :
{
  "classe": "M_SURVEY",
  "sous_type": "M_SURVEY_OI",
  "confiance": 0.90,
  "raison": "2 sorties OI sans réponse depuis 12 jours, DPR non active",
  "criteres_declencheurs": ["SORTIE_OI_SANS_RETOUR_12j", "SORTIES_OI_MULTIPLES_2"]
}

EXEMPLE 3 — CONSULTANT (DPR active)
Input : sorties_oi=1, jours_sortie=8, dpr_active=OUI
Output :
{
  "classe": "CONSULTANT",
  "sous_type": "CONSULTANT",
  "confiance": 0.85,
  "raison": "DPR active et non dépassée, attendre l'échéance avant escalade",
  "criteres_declencheurs": ["DPR_ACTIVE_NON_DEPASSEE"]
}

EXEMPLE 4 — CONSULTANT (exclusion DERCO)
Input : has_derco=OUI
Output :
{
  "classe": "CONSULTANT",
  "sous_type": "CONSULTANT",
  "confiance": 0.95,
  "raison": "Dérangement collectif (DERCO) actif - exclusion globale",
  "criteres_declencheurs": ["DERCO_ACTIF"]
}

EXEMPLE 5 — Cas borderline (ticket récent)
Input : age=5j, nb_commentaires=15, sorties_oi=0
Output :
{
  "classe": "CONSULTANT",
  "sous_type": "CONSULTANT",
  "confiance": 0.70,
  "raison": "Ticket récent (5j) en traitement normal, aucun signal d'escalade",
  "criteres_declencheurs": []
}

═══════════════════════════════════════════════════════════════════════════
RAPPEL CRUCIAL : Ta réponse doit être UNIQUEMENT un objet JSON valide.
Pas de texte avant. Pas de texte après. Pas de markdown. Juste le JSON.
═══════════════════════════════════════════════════════════════════════════"""


# =============================================================================
# USER PROMPT BUILDER
# =============================================================================


def build_user_prompt(features: TicketFeatures) -> str:
    """Construit le prompt utilisateur structuré pour un ticket.

    Format optimisé pour :
    - Lisibilité par le LLM (sections claires)
    - Préservation des signaux clés
    - Limitation tokens (texte début + fin uniquement)
    """
    age = features.age_ticket_jours
    nb_com = features.nb_commentaires
    nb_roi = features.nb_roi
    nb_pms = features.nb_pms
    nb_def = features.nb_def
    nb_tso = features.nb_tso
    nb_jso = features.nb_jso
    nb_reiterations = features.nb_reiterations
    nb_sorties_oi = features.nb_sorties_oi
    nb_sorties_oi_sans = features.nb_sorties_oi_sans_reponse
    msv_jours = features.msv_oi_jours_depuis_sortie
    msv_dpr_active = features.msv_oi_dpr_non_depassee
    msv_deja = features.msv_deja_lance
    flag_pritp1 = features.flag_pritp1_actif
    flag_snosu8 = features.flag_snosu8_actif
    has_derco = features.has_derco
    has_exf = features.has_exf
    nb_ch_entite = features.nb_changements_entite

    # Texte tronqué pour limiter tokens
    texte_debut = features.texte_debut[:2000]
    texte_fin = features.texte_fin[:2000]

    return f"""TICKET À CLASSIFIER : {features.ticket_id}

═══ STATISTIQUES STRUCTURELLES ═══
  • Âge ticket           : {age} jours
  • Nombre commentaires  : {nb_com}
  • Changements entité   : {nb_ch_entite}

═══ INTERVENTIONS ═══
  • Premiers RDV (PMS)   : {nb_pms}
  • RDV OI (ROI)         : {nb_roi}
  • Défauts résolus DEF  : {nb_def}
  • Transferts TSO       : {nb_tso}
  • Échecs JSO           : {nb_jso}
  • Réitérations         : {nb_reiterations}

═══ SIGNAUX OI (Opérateur Infrastructure) ═══
  • Sorties OI totales              : {nb_sorties_oi}
  • Sorties OI SANS réponse         : {nb_sorties_oi_sans}
  • Jours depuis dernière sortie OI : {msv_jours}
  • DPR active (non dépassée)       : {"OUI" if msv_dpr_active else "NON"}
  • M_SURVEY déjà lancé             : {"OUI" if msv_deja else "NON"}

═══ SIGNAUX BLOQUANTS ═══
  • PRITP1 actif (TP)         : {"OUI" if flag_pritp1 else "NON"}
  • SNOSU8 actif (AGIR)       : {"OUI" if flag_snosu8 else "NON"}
  • DERCO détecté (EXCLUSION) : {"OUI" if has_derco else "NON"}
  • EXF en cours (EXCLUSION)  : {"OUI" if has_exf else "NON"}

═══ PREMIERS COMMENTAIRES (contexte initial) ═══
{texte_debut}

═══ DERNIERS COMMENTAIRES (état actuel) ═══
{texte_fin}

═══════════════════════════════════════════════════════════════════════════
Applique les règles métier dans l'ordre de priorité.
Réponds UNIQUEMENT avec le JSON demandé."""
