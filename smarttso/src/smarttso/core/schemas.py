"""Schémas Pydantic pour validation des données.

Ces schémas définissent les structures de données utilisées partout dans
le projet. Pydantic v2 garantit la validation à l'exécution.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


# =============================================================================
# ÉNUMÉRATIONS
# =============================================================================


class TicketClass(str, Enum):
    """Classes principales de classification."""

    CONSULTANT = "CONSULTANT"
    M_SURVEY = "M_SURVEY"
    SVT = "SVT"

    @classmethod
    def values(cls) -> list[str]:
        return [c.value for c in cls]


class TicketSubType(str, Enum):
    """Sous-types fins de classification."""

    CONSULTANT = "CONSULTANT"
    M_SURVEY_OI = "M_SURVEY_OI"
    M_SURVEY_TP = "M_SURVEY_TP"
    M_SURVEY_AGIR = "M_SURVEY_AGIR"
    M_SURVEY_CABL = "M_SURVEY_CABL"
    SVT = "SVT"


class ConfidenceLevel(str, Enum):
    """Niveaux de confiance des prédictions."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"

    @classmethod
    def from_score(cls, score: float) -> "ConfidenceLevel":
        if score >= 0.85:
            return cls.HIGH
        if score >= 0.65:
            return cls.MEDIUM
        return cls.LOW


class LLMProvider(str, Enum):
    """Providers LLM supportés."""

    GROQ = "groq"
    CEREBRAS = "cerebras"
    OPENROUTER = "openrouter"
    MISTRAL = "mistral"
    VLLM = "vllm"
    OLLAMA = "ollama"


# =============================================================================
# MODÈLES DE DONNÉES MÉTIER
# =============================================================================


class TicketFeatures(BaseModel):
    """Features structurées d'un ticket TSO.

    Inputs nettoyés à partir des données Océane.
    """

    model_config = ConfigDict(extra="allow")

    ticket_id: str = Field(..., description="Identifiant unique du ticket")

    # Statistiques temporelles
    age_ticket_jours: int = Field(default=0, ge=0)
    duree_jours_ouvres: int = Field(default=0, ge=0)
    duree_max_silence_h: float = Field(default=0.0, ge=0.0)

    # Volumétrie
    nb_commentaires: int = Field(default=0, ge=0)
    nb_com_bot: int = Field(default=0, ge=0)
    nb_com_human: int = Field(default=0, ge=0)
    nb_changements_entite: int = Field(default=0, ge=0)

    # Interventions
    nb_pms: int = Field(default=0, ge=0, description="Premiers RDV")
    nb_roi: int = Field(default=0, ge=0, description="RDV OI")
    nb_def: int = Field(default=0, ge=0, description="Défauts résolus")
    nb_tso: int = Field(default=0, ge=0, description="Transferts TSO")
    nb_jso: int = Field(default=0, ge=0, description="Échecs JSO")
    nb_reiterations: int = Field(default=0, ge=0)

    # Signaux OI
    nb_sorties_oi: int = Field(default=0, ge=0)
    nb_sorties_oi_sans_reponse: int = Field(default=0, ge=0)
    msv_oi_jours_depuis_sortie: int = Field(default=0, ge=0)
    msv_oi_dpr_non_depassee: int = Field(default=0, ge=0, le=1)
    msv_deja_lance: int = Field(default=0, ge=0, le=1)

    # Flags
    flag_pritp1_actif: int = Field(default=0, ge=0, le=1)
    flag_snosu8_actif: int = Field(default=0, ge=0, le=1)
    has_derco: int = Field(default=0, ge=0, le=1)
    has_exf: int = Field(default=0, ge=0, le=1)

    # Texte
    texte_debut: str = Field(default="", max_length=10000)
    texte_fin: str = Field(default="", max_length=10000)

    @field_validator("ticket_id")
    @classmethod
    def validate_ticket_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("ticket_id ne peut pas être vide")
        return v.strip()


class LLMAnnotation(BaseModel):
    """Résultat d'annotation par un LLM."""

    ticket_id: str
    classe: TicketClass
    sous_type: TicketSubType
    confiance: float = Field(..., ge=0.0, le=1.0)
    raison: str = Field(default="")
    criteres_declencheurs: list[str] = Field(default_factory=list)

    # Métadonnées
    provider: LLMProvider
    model_name: str
    latency_ms: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    error: Optional[str] = None


class ConsensusResult(BaseModel):
    """Résultat du consensus multi-LLM."""

    ticket_id: str

    # Annotations individuelles
    annotations: list[LLMAnnotation]

    # Décision finale
    classe_finale: TicketClass
    sous_type_final: TicketSubType
    confiance_finale: float = Field(..., ge=0.0, le=1.0)

    # Métadonnées consensus
    nb_llms: int = Field(..., ge=1)
    nb_accord: int = Field(..., ge=0)
    accord_complet: bool = False
    needs_human_review: bool = False

    @property
    def taux_accord(self) -> float:
        return self.nb_accord / self.nb_llms if self.nb_llms > 0 else 0.0


# =============================================================================
# MODÈLES API
# =============================================================================


class PredictionRequest(BaseModel):
    """Requête de prédiction API."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    features: TicketFeatures
    return_explanation: bool = Field(default=False)


class PredictionResponse(BaseModel):
    """Réponse de prédiction API."""

    ticket_id: str
    classe: TicketClass
    sous_type: TicketSubType
    confiance: float = Field(..., ge=0.0, le=1.0)
    confidence_level: ConfidenceLevel

    # Probabilités par classe
    probabilities: dict[str, float]

    # Explainability (optionnel)
    explanation: Optional[dict[str, Any]] = None

    # Métadonnées
    model_version: str
    latency_ms: int
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class BatchPredictionRequest(BaseModel):
    """Requête de prédiction en batch."""

    tickets: list[TicketFeatures] = Field(..., min_length=1, max_length=1000)
    return_explanation: bool = False


class BatchPredictionResponse(BaseModel):
    """Réponse de prédiction en batch."""

    predictions: list[PredictionResponse]
    nb_success: int
    nb_errors: int
    total_latency_ms: int


class HealthResponse(BaseModel):
    """Réponse health check."""

    status: str = "healthy"
    version: str
    model_loaded: bool
    uptime_seconds: int
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# =============================================================================
# MODÈLES TRAINING
# =============================================================================


class TrainingMetrics(BaseModel):
    """Métriques d'évaluation training."""

    accuracy: float = Field(..., ge=0.0, le=1.0)
    f1_macro: float = Field(..., ge=0.0, le=1.0)
    f1_weighted: float = Field(..., ge=0.0, le=1.0)
    cohen_kappa: float = Field(..., ge=-1.0, le=1.0)

    # Par classe
    per_class: dict[str, dict[str, float]]

    # Confusion matrix
    confusion_matrix: list[list[int]]
    classes: list[str]

    # Recall critique pour SVT
    recall_svt: float = Field(..., ge=0.0, le=1.0)


class TrainingConfig(BaseModel):
    """Configuration training."""

    model_name: str = "camembert/camembertav2-base"
    max_length: int = Field(default=512, ge=128, le=2048)
    batch_size: int = Field(default=16, ge=1, le=128)
    learning_rate: float = Field(default=2e-5, gt=0.0)
    num_epochs: int = Field(default=8, ge=1, le=50)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=0.5)
    weight_decay: float = Field(default=0.01, ge=0.0)
    dropout: float = Field(default=0.1, ge=0.0, le=0.5)
    use_focal_loss: bool = True
    focal_gamma: float = Field(default=2.0, ge=0.0)
    early_stopping_patience: int = Field(default=3, ge=1)
    seed: int = 42
