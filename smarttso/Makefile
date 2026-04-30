# =============================================================================
# SmartTSO Makefile — Commandes simplifiées
# =============================================================================
# Usage : make <commande>
# =============================================================================

.PHONY: help install test lint format type-check clean
.PHONY: docker-build docker-up docker-down docker-logs
.PHONY: sample annotate-test annotate consensus
.PHONY: prepare train evaluate
.PHONY: api load-test deploy

# Variable par défaut
SHELL := /bin/bash
N ?= 5000  # Nombre de tickets pour sample

# Couleurs pour terminal
BLUE = \033[34m
GREEN = \033[32m
YELLOW = \033[33m
RESET = \033[0m

help: ## Afficher l'aide
	@echo "$(BLUE)╔══════════════════════════════════════════════════════════╗$(RESET)"
	@echo "$(BLUE)║              SmartTSO - Commandes disponibles            ║$(RESET)"
	@echo "$(BLUE)╚══════════════════════════════════════════════════════════╝$(RESET)"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  $(GREEN)%-20s$(RESET) %s\n", $$1, $$2}'

# =============================================================================
# Installation
# =============================================================================

install: ## Installer les dépendances Python
	@echo "$(YELLOW)Installation des dépendances...$(RESET)"
	pip install -e ".[dev]"

install-prod: ## Installer pour production
	pip install -e ".[production]"

pre-commit: ## Installer les hooks pre-commit
	pre-commit install
	pre-commit run --all-files

# =============================================================================
# Qualité du code
# =============================================================================

test: ## Lancer les tests unitaires
	@echo "$(YELLOW)Lancement des tests...$(RESET)"
	pytest tests/unit -v

test-integration: ## Tests d'intégration
	pytest tests/integration -v

test-all: ## Tous les tests
	pytest -v

lint: ## Linting avec ruff
	@echo "$(YELLOW)Linting...$(RESET)"
	ruff check src tests

format: ## Formater le code
	@echo "$(YELLOW)Formatage...$(RESET)"
	black src tests
	ruff check --fix src tests

type-check: ## Vérification des types
	@echo "$(YELLOW)Type checking...$(RESET)"
	mypy src

quality: lint type-check ## Tous les checks de qualité

# =============================================================================
# Docker
# =============================================================================

docker-build: ## Build des images Docker
	@echo "$(YELLOW)Build des images Docker...$(RESET)"
	docker compose build

docker-up: ## Lancer la stack
	@echo "$(YELLOW)Démarrage de la stack...$(RESET)"
	docker compose up -d
	@echo ""
	@echo "$(GREEN)✓ Stack démarrée :$(RESET)"
	@echo "  - API       : http://localhost:8000"
	@echo "  - API Docs  : http://localhost:8000/docs"
	@echo "  - MLflow    : http://localhost:5000"
	@echo "  - Grafana   : http://localhost:3000 (admin/admin)"
	@echo "  - Prometheus: http://localhost:9090"

docker-down: ## Arrêter la stack
	docker compose down

docker-logs: ## Voir les logs
	docker compose logs -f

docker-restart: ## Redémarrer la stack
	docker compose restart

docker-clean: ## Nettoyer (ATTENTION supprime données)
	docker compose down -v
	docker system prune -f

health-check: ## Vérifier l'état des services
	@curl -sf http://localhost:8000/health || echo "$(YELLOW)API non disponible$(RESET)"
	@curl -sf http://localhost:5000 > /dev/null && echo "$(GREEN)✓ MLflow OK$(RESET)" || echo "$(YELLOW)MLflow non disponible$(RESET)"
	@curl -sf http://localhost:3000 > /dev/null && echo "$(GREEN)✓ Grafana OK$(RESET)" || echo "$(YELLOW)Grafana non disponible$(RESET)"

# =============================================================================
# PHASE 1 — Annotation
# =============================================================================

sample: ## Échantillonner N tickets (make sample N=5000)
	@echo "$(YELLOW)Échantillonnage de $(N) tickets...$(RESET)"
	docker compose exec api python -m smarttso.scripts.sample \
		--input data/raw/03_tickets_features.parquet \
		--output data/samples/sample_$(N).parquet \
		--n-samples $(N)

annotate-test: ## Tester l'annotation sur 50 tickets
	@echo "$(YELLOW)Test annotation sur 50 tickets...$(RESET)"
	docker compose exec api python -m smarttso.scripts.annotate \
		--input data/samples/sample_5000.parquet \
		--output data/annotated/test_50.parquet \
		--strategy single \
		--sample 50

annotate: ## Annotation complète multi-LLM
	@echo "$(YELLOW)Annotation complète multi-LLM...$(RESET)"
	docker compose exec api python -m smarttso.scripts.annotate \
		--input data/samples/sample_5000.parquet \
		--output data/annotated/full_5000.parquet \
		--strategy consensus \
		--workers 4

# =============================================================================
# PHASE 2 — Training
# =============================================================================

prepare: ## Préparer le dataset pour training
	docker compose exec api python -m smarttso.scripts.prepare_dataset \
		--input data/annotated/full_5000.parquet \
		--output data/splits/

train: ## Lancer le fine-tuning (préfère Kaggle)
	@echo "$(YELLOW)Pour Kaggle : ouvrir notebooks/kaggle_finetune.ipynb$(RESET)"
	docker compose exec api python -m smarttso.scripts.train

evaluate: ## Évaluation complète
	docker compose exec api python -m smarttso.scripts.evaluate

# =============================================================================
# PHASE 3 — Production
# =============================================================================

api: ## Lancer l'API en local (sans Docker)
	uvicorn smarttso.api.app:app --reload --host 0.0.0.0 --port 8000

load-test: ## Tests de charge avec Locust
	docker compose exec api locust -f tests/load/locustfile.py

deploy: ## Déployer en production (à adapter)
	@echo "$(YELLOW)Préparation du déploiement...$(RESET)"
	docker compose -f docker-compose.prod.yml up -d

# =============================================================================
# Utilitaires
# =============================================================================

clean: ## Nettoyer fichiers temporaires
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete

shell: ## Shell dans le container API
	docker compose exec api bash

logs-api: ## Logs de l'API uniquement
	docker compose logs -f api

logs-mlflow: ## Logs MLflow
	docker compose logs -f mlflow
