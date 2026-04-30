# SmartTSO — Système Intelligent de Classification de Tickets

> Pipeline ML production-grade pour automatiser la classification des tickets d'incidents fibre optique chez Orange TSO.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](https://www.docker.com/)

## Vue d'ensemble

SmartTSO classe automatiquement les tickets d'incidents en 3 catégories métier :

- **CONSULTANT** — Cas nécessitant analyse humaine
- **M_SURVEY** — Escalade automatique (OI, TP, AGIR, CABL)
- **SVT** — Intervention spécialisée terrain

### Architecture en 3 phases

```
┌────────────────────────────────────────────────────────────────┐
│ PHASE 1 — ANNOTATION (Multi-LLM Consensus)                    │
│   Tickets bruts → LLMs gratuits → Labels haute qualité        │
│   Outils : Groq + Cerebras + OpenRouter                       │
└────────────────────────────────────────────────────────────────┘
                              ↓
┌────────────────────────────────────────────────────────────────┐
│ PHASE 2 — FINE-TUNING (Knowledge Distillation)                │
│   Labels propres → CamemBERTa-base → Modèle de production     │
│   Outils : HuggingFace + MLflow + Kaggle T4                   │
└────────────────────────────────────────────────────────────────┘
                              ↓
┌────────────────────────────────────────────────────────────────┐
│ PHASE 3 — PRODUCTION (Déploiement Orange)                     │
│   Modèle local + FastAPI + Monitoring                         │
│   Outils : Docker + Prometheus + Grafana                      │
└────────────────────────────────────────────────────────────────┘
```

## Stack technique professionnelle

| Composant | Outil | Pourquoi |
|-----------|-------|----------|
| Config management | **Hydra** | Standard FAIR/Meta, configs hiérarchiques |
| Experiment tracking | **MLflow** | Standard industrie, UI complète |
| Validation données | **Pydantic v2** | Type safety, performant |
| LLM abstraction | **OpenAI SDK** | Compatible Groq/Cerebras/OpenRouter/vLLM |
| Fine-tuning | **HuggingFace** | Standard de facto |
| API production | **FastAPI** | Async, auto-docs, validation |
| Tests | **pytest + hypothesis** | Tests rigoureux + property-based |
| Code quality | **ruff + mypy** | Linting + type checking |
| Déploiement | **Docker Compose** | Reproductible, simple |
| Monitoring | **Prometheus + Grafana** | Standard observabilité |
| Drift detection | **Evidently AI** | Detection de drift production |

## Démarrage rapide (5 minutes)

```bash
# 1. Cloner le repo
git clone <repo-url> smarttso && cd smarttso

# 2. Créer .env avec tes clés API
cp .env.example .env
# Éditer .env et ajouter au moins une clé :
#   GROQ_API_KEY=gsk_...
#   CEREBRAS_API_KEY=csk-...
#   OPENROUTER_API_KEY=sk-or-...

# 3. Lancer la stack complète avec Docker
docker-compose up -d

# 4. Vérifier que tout marche
make health-check

# 5. Annoter 50 tickets de test
make annotate-test
```

## Documentation

- **[GUIDE_DEMARRAGE.md](docs/GUIDE_DEMARRAGE.md)** — Setup complet pour débutants Docker/Windows
- **[ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Décisions architecturales détaillées
- **[API_REFERENCE.md](docs/API_REFERENCE.md)** — Documentation API FastAPI
- **[DEPLOYMENT.md](docs/DEPLOYMENT.md)** — Déploiement production Orange
- **[PFE_REPORT.md](docs/PFE_REPORT.md)** — Sections rapport PFE

## Structure du projet

```
smarttso/
├── conf/                    # Configurations Hydra (YAML)
├── src/smarttso/           # Code source principal
│   ├── core/               # Schémas Pydantic + règles métier
│   ├── annotation/         # Phase 1 : Multi-LLM annotation
│   ├── training/           # Phase 2 : Fine-tuning
│   ├── inference/          # Phase 3 : Inférence production
│   ├── api/                # FastAPI server
│   ├── monitoring/         # Métriques, logs, drift
│   └── utils/              # Utilitaires
├── tests/                  # Tests unitaires + intégration
├── notebooks/              # Analyses Jupyter
├── scripts/                # Scripts CLI
├── deploy/                 # Configs déploiement
├── docs/                   # Documentation
├── docker-compose.yml      # Stack complète
├── Dockerfile              # Image production
├── pyproject.toml          # Deps + config tools
└── Makefile                # Commandes simplifiées
```

## Commandes principales (Makefile)

```bash
# Installation
make install              # Installer dépendances
make pre-commit           # Hooks qualité code

# Phase 1 — Annotation
make sample N=5000        # Échantillonner N tickets
make annotate-test        # Tester sur 50 tickets
make annotate             # Annotation complète multi-LLM
make consensus            # Calculer consensus

# Phase 2 — Training
make prepare              # Préparer dataset HF
make train                # Lancer fine-tuning
make evaluate             # Évaluation complète

# Phase 3 — Production
make api                  # Lancer API en local
make docker-build         # Build images Docker
make docker-up            # Lancer stack production
make load-test            # Tests de charge

# Qualité
make test                 # Tests unitaires
make lint                 # Linting (ruff)
make format               # Formatage (black)
make type-check           # Type checking (mypy)
```

## Performances cibles

| Métrique | Cible | Pourquoi |
|----------|-------|----------|
| F1-macro | ≥ 0.85 | Équilibre toutes classes |
| Recall SVT | ≥ 0.90 | Critique : ne pas manquer SVT |
| Latence p95 | < 100ms | Production temps réel |
| Throughput | > 100 tps | 5000 tickets/jour facile |
| Disponibilité | 99.9% | SLA production |

## Auteurs

- **Oumayma Khalfallah, Eya Aydi, Amira Trabelsi, Adam Blanco**
- Projet PFE — Mantu/Amaris pour Orange TSO Normandie

## Licence

MIT — Voir [LICENSE](LICENSE)
