# Guide de Démarrage SmartTSO

> Guide pas-à-pas pour débutants Docker / Windows

## Prérequis (Windows)

### 1. Installer Docker Desktop

**Étapes** :

1. Aller sur https://www.docker.com/products/docker-desktop/
2. Télécharger "Docker Desktop for Windows"
3. **AVANT** d'installer, activer WSL2 :
   - Ouvrir PowerShell **en administrateur** (clic droit → "Exécuter en administrateur")
   - Taper :
     ```powershell
     wsl --install
     ```
   - Redémarrer Windows
4. Installer Docker Desktop (double-clic sur l'installateur)
5. Au premier lancement, accepter les conditions
6. Docker Desktop doit afficher "Docker Engine running" (icône baleine en bas à droite)

**Vérifier l'installation** (PowerShell) :
```powershell
docker --version
# Devrait afficher : Docker version 24.x.x
docker compose version
# Devrait afficher : Docker Compose version v2.x.x
```

Si erreur → redémarrer Windows + relancer Docker Desktop.

### 2. Installer Git

1. Télécharger : https://git-scm.com/download/win
2. Installer (toutes options par défaut OK)
3. Vérifier (PowerShell) :
   ```powershell
   git --version
   ```

### 3. Installer Python 3.10+

1. Télécharger : https://www.python.org/downloads/
2. **IMPORTANT** : cocher "Add Python to PATH" lors de l'installation
3. Vérifier :
   ```powershell
   python --version
   # Devrait afficher : Python 3.10.x ou plus
   ```

### 4. Installer un éditeur de code

**VS Code** recommandé : https://code.visualstudio.com/

Extensions utiles à installer :
- Python (Microsoft)
- Docker (Microsoft)
- Pylance
- Even Better TOML

## Étape 1 : Cloner et configurer le projet

### 1.1 Ouvrir un terminal

Ouvrir PowerShell (pas en admin pour la suite) ou Windows Terminal.

### 1.2 Cloner le projet

```powershell
# Créer un dossier de travail
cd C:\Users\TonNom\Documents
mkdir Projets
cd Projets

# Cloner le repo (remplace par ton URL git)
git clone <ton-repo-url> smarttso
cd smarttso
```

### 1.3 Configurer les variables d'environnement

```powershell
# Copier le template
copy .env.example .env

# Ouvrir .env dans VS Code
code .env
```

**Remplir AU MOINS une clé API** (gratuites toutes les trois) :

#### Option A — Groq Cloud (RECOMMANDÉ)

1. Aller sur https://console.groq.com/keys
2. Créer un compte (gratuit, juste un email)
3. Cliquer "Create API Key"
4. Copier la clé (commence par `gsk_...`)
5. Coller dans `.env` :
   ```
   GROQ_API_KEY=gsk_xxxxxxxxxxxxx
   ```

#### Option B — Cerebras (le plus rapide)

1. Aller sur https://cloud.cerebras.ai
2. S'inscrire (gratuit)
3. API Keys → "Create New Key"
4. Coller dans `.env` :
   ```
   CEREBRAS_API_KEY=csk-xxxxxxxxxxxxx
   ```

#### Option C — OpenRouter (le plus de modèles)

1. Aller sur https://openrouter.ai/keys
2. S'inscrire (gratuit avec Google/GitHub)
3. Créer une clé
4. Coller dans `.env` :
   ```
   OPENROUTER_API_KEY=sk-or-xxxxxxxxxxxxx
   ```

**RECOMMANDATION** : Inscris-toi aux 3 (10 minutes) pour avoir le **multi-LLM consensus** maximum. Tous gratuits.

### 1.4 Vérifier la configuration

```powershell
# Afficher le contenu de .env (vérifier qu'au moins une clé est remplie)
type .env
```

## Étape 2 : Lancer la stack avec Docker

### 2.1 Démarrer Docker Desktop

S'assurer que Docker Desktop est lancé (icône baleine visible).

### 2.2 Build et lancer les services

```powershell
# Premier build (prend 5-10 min la première fois, ensuite c'est instantané)
docker compose build

# Lancer en arrière-plan
docker compose up -d

# Vérifier que tout tourne
docker compose ps
```

Tu dois voir :
- `smarttso-api` : Up
- `smarttso-mlflow` : Up
- `smarttso-prometheus` : Up
- `smarttso-grafana` : Up

### 2.3 Vérifier l'accès

Ouvrir dans le navigateur :

| Service | URL | Description |
|---------|-----|-------------|
| **API SmartTSO** | http://localhost:8000 | API principale |
| **API Docs** | http://localhost:8000/docs | Documentation Swagger |
| **MLflow** | http://localhost:5000 | Tracking expériences |
| **Grafana** | http://localhost:3000 | Dashboards (login: admin/admin) |
| **Prometheus** | http://localhost:9090 | Métriques |

## Étape 3 : Première utilisation (annotation de test)

### 3.1 Préparer les données

Place ton fichier `tickets_features.parquet` dans `data/raw/` :

```powershell
mkdir data\raw
# Copie ton fichier ici, par exemple :
copy C:\path\vers\03_tickets_features.parquet data\raw\
```

### 3.2 Échantillonner 50 tickets pour test

```powershell
docker compose exec api python -m smarttso.scripts.sample `
  --input data/raw/03_tickets_features.parquet `
  --output data/samples/test_50.parquet `
  --n-samples 50
```

### 3.3 Annoter avec multi-LLM consensus

```powershell
docker compose exec api python -m smarttso.scripts.annotate `
  --input data/samples/test_50.parquet `
  --output data/annotated/test_50.parquet `
  --strategy consensus
```

### 3.4 Voir les résultats

Ouvrir le fichier `data/annotated/test_50.parquet` :

```powershell
# Convertir en CSV pour Excel
docker compose exec api python -c "import pandas as pd; pd.read_parquet('data/annotated/test_50.parquet').to_csv('data/annotated/test_50.csv', sep=';')"

# Ouvrir dans Excel
start data\annotated\test_50.csv
```

Vérifier manuellement 5-10 tickets : la classification est-elle bonne ?

## Étape 4 : Annotation complète (5000 tickets)

Si le test sur 50 tickets est correct :

```powershell
# Échantillonner 5000 tickets stratifiés
docker compose exec api python -m smarttso.scripts.sample `
  --input data/raw/03_tickets_features.parquet `
  --output data/samples/full_5000.parquet `
  --n-samples 5000

# Annoter (peut prendre 1-2h selon les rate limits)
docker compose exec api python -m smarttso.scripts.annotate `
  --input data/samples/full_5000.parquet `
  --output data/annotated/full_5000.parquet `
  --strategy consensus `
  --workers 4
```

Suis l'avancement dans MLflow : http://localhost:5000

## Étape 5 : Fine-tuning sur Kaggle

Pour le fine-tuning CamemBERTa, on utilise Kaggle (GPU T4 gratuit).

### 5.1 Préparer les données pour Kaggle

```powershell
# Préparer le dataset (split train/val/test)
docker compose exec api python -m smarttso.scripts.prepare_dataset `
  --input data/annotated/full_5000.parquet `
  --output data/splits/
```

### 5.2 Upload sur Kaggle

1. Créer un compte Kaggle : https://www.kaggle.com
2. Créer un nouveau Dataset :
   - "Create" → "New Dataset"
   - Upload : `data/splits/train.parquet`, `val.parquet`, `test.parquet`
   - Nommer : `smarttso-dataset`
3. Créer un nouveau Notebook
4. Settings → Accelerator → **GPU T4 x2**
5. Add Data → ton dataset `smarttso-dataset`

### 5.3 Lancer le fine-tuning

Copier le contenu de `notebooks/kaggle_finetune.ipynb` dans ton notebook Kaggle, puis "Run All".

**Durée** : ~2-3h avec T4
**Résultat** : modèle `model_best.pt` à télécharger

### 5.4 Récupérer le modèle

Télécharger `model_best.pt` depuis Kaggle, le placer dans :
```
models/camemberta_v1/model_best.pt
```

## Étape 6 : Production

### 6.1 Tester l'API

```powershell
# Test simple
curl http://localhost:8000/health

# Classifier un ticket
curl -X POST http://localhost:8000/predict `
  -H "Content-Type: application/json" `
  -H "X-API-Key: changeme_generate_a_secure_key_for_production" `
  -d '{
    "ticket_id": "TEST001",
    "age_ticket_jours": 95,
    "nb_commentaires": 250,
    "nb_roi": 4,
    "texte_debut": "Premier commentaire...",
    "texte_fin": "Dernier commentaire..."
  }'
```

### 6.2 Voir les métriques

- Grafana : http://localhost:3000 (admin/admin)
- Dashboard "SmartTSO Production" : déjà configuré

## Commandes utiles

```powershell
# Voir les logs
docker compose logs -f api

# Redémarrer un service
docker compose restart api

# Arrêter tout
docker compose down

# Tout redémarrer
docker compose up -d

# Reconstruire après modification de code
docker compose build api
docker compose up -d api

# Entrer dans un container
docker compose exec api bash

# Nettoyer (ATTENTION : supprime données)
docker compose down -v
```

## Résolution de problèmes courants

### "Docker Desktop n'arrive pas à démarrer"
- Vérifier que WSL2 est installé : `wsl --status`
- Activer la virtualisation dans le BIOS (touche F2/F12 au démarrage)
- Redémarrer Windows

### "port already in use"
Un autre programme utilise le port. Pour 8000 :
```powershell
# Trouver qui utilise le port
netstat -ano | findstr :8000

# Tuer le process (remplacer 1234 par le PID trouvé)
taskkill /PID 1234 /F
```

Ou changer le port dans `docker-compose.yml`.

### "Module not found"
```powershell
docker compose build --no-cache
docker compose up -d
```

### "API key invalid"
Vérifier que `.env` contient bien la clé sans espaces ni guillemets :
```
GROQ_API_KEY=gsk_xxxxxx
```
Pas :
```
GROQ_API_KEY="gsk_xxxxxx"  ← MAUVAIS
GROQ_API_KEY = gsk_xxxxxx  ← MAUVAIS
```

### Le LLM est trop lent
- Vérifier ton quota free tier (Groq : 14400 req/jour)
- Réduire `workers` à 2 ou 1
- Utiliser un seul LLM au lieu du consensus

## Ressources

- **Docker** : https://docs.docker.com/get-started/
- **Groq** : https://console.groq.com/docs
- **Cerebras** : https://inference-docs.cerebras.ai
- **MLflow** : https://mlflow.org/docs/
- **HuggingFace** : https://huggingface.co/docs

## Support

Si tu rencontres un problème :
1. Vérifier les logs : `docker compose logs api`
2. Consulter [TROUBLESHOOTING.md](TROUBLESHOOTING.md)
3. Ouvrir une issue sur le repo
