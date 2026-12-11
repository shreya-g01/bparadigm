DOCKER_IMAGE_NAME ?= bparadigm-api
DOCKER_LOCAL_PORT ?= 8000
ENV_FILE_FLAG := $(if $(wildcard .env),--env-file .env,)

#======================#
# Install, clean, test #
#======================#

install_requirements:
	@pip install -r requirements.txt

install:
	@pip install . -U

install_dev:
	@pip install -r requirements_dev.txt

install_ml:
	@pip install -r requirements_ml.txt

test:
	python -m pytest

lint:
	ruff check bparadigm api dashboard scripts tests

clean:
	@rm -f */version.txt
	@rm -f .coverage
	@rm -fr */__pycache__ */*.pyc __pycache__
	@rm -fr build dist
	@rm -fr *.egg-info .pytest_cache .ruff_cache

test_structure:
	@bash tests/test_structure.sh

#======================#
#    Pipeline steps    #
#======================#
# Each target runs one script; see PROJECT_COMPLETION_GUIDE.md for details.

data_download:          ## TweetEval (+ Amazon if a URL is configured)
	python scripts/download_datasets.py

data_prepare:           ## Amazon reviews -> train.csv / test.csv
	python scripts/prepare_dataset.py

train_baseline:         ## TF-IDF + logistic regression (seconds)
	python scripts/train_sentiment.py
	python scripts/evaluate_baseline.py

evaluate_minilm:        ## fine-tuned MiniLM on the Amazon test split (minutes)
	python scripts/evaluate_transformer.py

train_roberta_smoke:    ## RoBERTa pipeline check (downloads ~500 MB base model)
	python scripts/train_roberta.py --profile smoke_test

reddit_preprocess:      ## Reddit archive CSV -> cleaned posts
	python scripts/run_preprocessing.py

reddit_sentiment:       ## cleaned posts -> MiniLM sentiment
	python scripts/predict.py

topics:                 ## BERTopic topic discovery (downloads ~90 MB embedder)
	python scripts/run_topic_discovery.py

insights:               ## brand / topic sentiment tables from reddit_enriched.csv
	python scripts/build_insights.py

register_models:        ## record metadata for the existing baseline and MiniLM models
	python scripts/register_model.py baseline
	python scripts/register_model.py minilm

test_cov:
	python -m pytest --cov=bparadigm --cov=api --cov-report=term-missing

#======================#
#          API         #
#======================#

run_api:
	uvicorn api.fast:app --reload --port 8000

run_dashboard:
	streamlit run dashboard/Home.py

# Production-style API start (what the container runs)
run_api_prod:
	uvicorn api.fast:app --host 0.0.0.0 --port $${PORT:-8000} --workers 1 --proxy-headers


#======================#
#          GCP         #
#======================#

gcloud-set-project:
	gcloud config set project $(GCP_PROJECT)



#======================#
#         Docker       #
#======================#

# Local images - using local computer's architecture
# i.e. linux/amd64 for Windows / Linux / Apple with Intel chip
#      linux/arm64 for Apple with Apple Silicon (M1 / M2 chip)

docker_build_local:
	docker build --tag=$(DOCKER_IMAGE_NAME):local .

docker_run_local:
	docker run --rm \
		-e PORT=8000 -p $(DOCKER_LOCAL_PORT):8000 \
		$(ENV_FILE_FLAG) \
		-v "$(CURDIR)/models:/app/models:ro" \
		$(DOCKER_IMAGE_NAME):local

docker_run_local_interactively:
	docker run -it \
		-e PORT=8000 -p $(DOCKER_LOCAL_PORT):8000 \
		$(ENV_FILE_FLAG) \
		$(DOCKER_IMAGE_NAME):local \
		bash

# Cloud images - using architecture compatible with cloud, i.e. linux/amd64

DOCKER_IMAGE_PATH := $(GCP_REGION)-docker.pkg.dev/$(GCP_PROJECT)/$(DOCKER_REPO_NAME)/$(DOCKER_IMAGE_NAME)

docker_show_image_path:
	@echo $(DOCKER_IMAGE_PATH)

docker_build:
	docker build \
		--platform linux/amd64 \
		-t $(DOCKER_IMAGE_PATH):prod .

# Alternative if previous doesn´t work. Needs additional setup.
# Probably don´t need this. Used to build arm on linux amd64
docker_build_alternative:
	docker buildx build --load \
		--platform linux/amd64 \
		-t $(DOCKER_IMAGE_PATH):prod .

docker_run:
	docker run \
		--platform linux/amd64 \
		-e PORT=8000 -p $(DOCKER_LOCAL_PORT):8000 \
		--env-file .env \
		$(DOCKER_IMAGE_PATH):prod

docker_run_interactively:
	docker run -it \
		--platform linux/amd64 \
		-e PORT=8000 -p $(DOCKER_LOCAL_PORT):8000 \
		--env-file .env \
		$(DOCKER_IMAGE_PATH):prod \
		bash

# Push and deploy to cloud

docker_allow:
	gcloud auth configure-docker $(GCP_REGION)-docker.pkg.dev

docker_create_repo:
	gcloud artifacts repositories create $(DOCKER_REPO_NAME) \
		--repository-format=docker \
		--location=$(GCP_REGION) \
		--description="Repository for storing docker images"

docker_push:
	docker push $(DOCKER_IMAGE_PATH):prod

docker_deploy:
	gcloud run deploy \
		--image $(DOCKER_IMAGE_PATH):prod \
		--memory $(GAR_MEMORY) \
		--region $(GCP_REGION) \
		--env-vars-file .env.yaml
