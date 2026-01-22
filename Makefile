# ==========================================
# Backend Setup Makefile
# ==========================================

# --- Configuration ---
SHELL := /bin/bash
ENV_NAME := lipsync-dinet
PYTHON_VERSION := 3.9.23

# --- Download Placeholders ---
# Update these URLs to point to your actual file locations
URL_MAIN_ZIP := https://storage.googleapis.com/flamai/team-data/arif/bare_metal_data_dinet/asserts.zip
URL_FILE_1   := https://storage.googleapis.com/flamai/team-data/arif/bare_metal_data_dinet/ffmpeg
URL_FILE_2   := https://storage.googleapis.com/flamai/team-data/arif/bare_metal_data_dinet/pipnet_resnet18_10x68x32x256_300w.pth

# --- Directory Placeholders ---
# Where files should go
DIR_UNZIP_ROOT := ./
DIR_SUB_1      := ./
DIR_SUB_2      := ./dinet_utils/

.PHONY: all env downloads install clean help

# Default target
all: env downloads install
	@echo "========================================================"
	@echo "Setup Complete!"
	@echo "To start, run: conda activate $(ENV_NAME)"
	@echo "========================================================"

help:
	@echo "Available commands:"
	@echo "  make          - Run full setup (env -> downloads -> install)"
	@echo "  make env      - Create the Conda environment"
	@echo "  make downloads- Download and organize files"
	@echo "  make install  - Install libraries (ffmpeg, uv, pyproject.toml, torchcodec)"
	@echo "  make clean    - Remove the conda environment and downloaded data"

# ------------------------------------------------------
# 1. Create Conda Environment
# ------------------------------------------------------
env:
	@echo ">>> Accepting Anaconda Terms of Service..."
	# The '-' prefix tells Make to continue even if this command warns/fails
	# (e.g., if TOS is already accepted or command doesn't exist on some setups)
	-conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
	-conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

	@echo ">>> Creating Conda environment: $(ENV_NAME)..."
	conda create -n $(ENV_NAME) python=$(PYTHON_VERSION) -y

# ------------------------------------------------------
# 2. Download and Place Files
# ------------------------------------------------------
downloads:
	@echo ">>> Setting up data directories..."
	mkdir -p $(DIR_UNZIP_ROOT)
	mkdir -p $(DIR_SUB_1)
	mkdir -p $(DIR_SUB_2)

	@echo ">>> Unzipping asserts(base lipsync checkpoint, deepspeech model)..."
	curl -L $(URL_MAIN_ZIP) -o asserts.zip
	unzip -o asserts.zip -d $(DIR_UNZIP_ROOT)
	rm asserts.zip

	@echo ">>> Downloading ffmpeg to $(DIR_SUB_1)..."
	curl -L $(URL_FILE_1) -o $(DIR_SUB_1)/$$(basename $(URL_FILE_1))

	@echo ">>> Downloading landmark detection model to $(DIR_SUB_2)..."
	curl -L $(URL_FILE_2) -o $(DIR_SUB_2)/$$(basename $(URL_FILE_2))

# ------------------------------------------------------
# 3. Install Dependencies
# ------------------------------------------------------
install:
	@echo ">>> Installing FFmpeg via Conda..."
	# Installing ffmpeg 5.1.0 from conda-forge
	conda install -n $(ENV_NAME) -c conda-forge ffmpeg==5.1.0 -y

	@echo ">>> Installing UV and Dependencies..."
	# 1. Install uv itself inside the env
	conda run -n $(ENV_NAME) pip install uv

	# 2. Use uv to install dependencies from pyproject.toml
	# We use 'uv pip install .' which reads the current directory's pyproject.toml
	# This works without a uv.lock file.
	conda run -n $(ENV_NAME) uv pip install .

	@echo ">>> Installing Torchcodec..."
	# 3. Install specific library with custom index-url
	conda run -n $(ENV_NAME) pip install torchcodec --index-url=https://download.pytorch.org/whl/cu128

# ------------------------------------------------------
# Cleanup
# ------------------------------------------------------
clean:
	@echo ">>> Cleaning up..."
	conda remove -n $(ENV_NAME) --all -y
	rm -rf ./data
	@echo "Cleanup complete."