#!/bin/bash
#
# DINet LipSync Fine-Tuning Complete Setup Script
# ================================================
# Downloads ALL required models and sets up the environment for
# TREPA-enabled fine-tuning.
#
# Usage:
#   chmod +x setup.sh
#   ./setup.sh
#
# Models downloaded to: /app/data/models/lipsync/
#

set -e

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

echo -e "${BLUE}============================================================${NC}"
echo -e "${BLUE}     DINet LipSync Fine-Tuning - Complete Setup Script      ${NC}"
echo -e "${BLUE}============================================================${NC}"
echo ""

# ============================================================================
# Configuration - Model URLs (from modal_app_dev.py)
# ============================================================================
MODEL_DIR="/app/data/models/lipsync"
ASSERTS_DIR="./asserts"

# Model URLs from GCS
NETG_URL="https://storage.googleapis.com/bucket-fi-development-apps-5b0640d5/models/lipsync/netG_base_model_AMP_DS_LPIPS_improved_AdaAT.pth"
NETS_URL="https://storage.googleapis.com/bucket-fi-development-apps-5b0640d5/models/lipsync/netS_model_epoch_10_DS_MSELoss_filtered_youtube.pth"
DEEPSPEECH_URL="https://storage.googleapis.com/bucket-fi-development-apps-5b0640d5/models/lipsync/output_graph.pb"
PIPNET_URL="https://storage.googleapis.com/bucket-fi-development-apps-5b0640d5/models/lipsync/pipnet_resnet18_10x68x32x256_300w.pth"

# VideoMAE v2 for TREPA Loss (HuggingFace)
VIDEOMAE_URL="https://huggingface.co/OpenGVLab/VideoMAE2/resolve/main/mae-g/vit_g_hybrid_pt_1200e_ssv2_ft.pth"

# ============================================================================
# Helper Functions
# ============================================================================
download_file() {
    local url=$1
    local dest=$2
    local name=$3
    
    if [ -f "$dest" ]; then
        local size=$(du -h "$dest" | cut -f1)
        echo -e "${GREEN}✓${NC} $name already exists (${size})"
        return 0
    fi
    
    echo -e "${YELLOW}⬇${NC} Downloading $name..."
    mkdir -p "$(dirname "$dest")"
    
    if command -v wget &> /dev/null; then
        wget -q --show-progress -O "$dest" "$url"
    elif command -v curl &> /dev/null; then
        curl -L -o "$dest" "$url" --progress-bar
    else
        echo -e "${RED}Error: Neither wget nor curl found${NC}"
        return 1
    fi
    
    if [ -f "$dest" ]; then
        local size=$(du -h "$dest" | cut -f1)
        echo -e "${GREEN}✓${NC} $name downloaded (${size})"
    else
        echo -e "${RED}✗${NC} Failed to download $name"
        return 1
    fi
}

# ============================================================================
# Step 1: Create Directories
# ============================================================================
echo -e "\n${CYAN}[1/6] Creating directories...${NC}"

mkdir -p "$MODEL_DIR"
mkdir -p "${ASSERTS_DIR}/training_model_weight/clip_training_256"
mkdir -p "${ASSERTS_DIR}/training_data/jsons_ds"
mkdir -p "${ASSERTS_DIR}/training_data/split_video_25fps"
mkdir -p "${ASSERTS_DIR}/augmentation_set_small/split_video_25fps_crop_face"
mkdir -p "${ASSERTS_DIR}/augmentation_set_small/split_video_25fps_deepspeech"

echo -e "${GREEN}✓${NC} Directories created"

# ============================================================================
# Step 2: Install Python Dependencies
# ============================================================================
echo -e "\n${CYAN}[2/6] Installing Python dependencies...${NC}"

if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt 2>/dev/null || pip install -r requirements.txt
    echo -e "${GREEN}✓${NC} Core dependencies installed"
else
    echo -e "${YELLOW}⚠${NC} requirements.txt not found, skipping"
fi

# Install einops for TREPA (if not in requirements)
pip install einops 2>/dev/null || true
echo -e "${GREEN}✓${NC} einops installed (required for TREPA)"

# ============================================================================
# Step 3: Download DINet Generator Model
# ============================================================================
echo -e "\n${CYAN}[3/6] Downloading DINet models...${NC}"

# netG - DINet Generator (pretrained base model)
download_file \
    "$NETG_URL" \
    "${MODEL_DIR}/netG_base_model_AMP_DS_LPIPS_improved_AdaAT.pth" \
    "DINet Generator (netG)"

# netS - SyncNet for lip-sync loss
download_file \
    "$NETS_URL" \
    "${MODEL_DIR}/netS_model_epoch_10_DS_MSELoss_filtered_youtube.pth" \
    "SyncNet (netS)"

# ============================================================================
# Step 4: Download DeepSpeech Model
# ============================================================================
echo -e "\n${CYAN}[4/6] Downloading DeepSpeech model...${NC}"

download_file \
    "$DEEPSPEECH_URL" \
    "${MODEL_DIR}/output_graph.pb" \
    "DeepSpeech Audio Feature Extractor"

# ============================================================================
# Step 5: Download PIPNet Landmark Model
# ============================================================================
echo -e "\n${CYAN}[5/6] Downloading landmark extraction model...${NC}"

download_file \
    "$PIPNET_URL" \
    "${MODEL_DIR}/pipnet_resnet18_10x68x32x256_300w.pth" \
    "PIPNet Landmark Detector"

# ============================================================================
# Step 6: Download VideoMAE v2 for TREPA Loss
# ============================================================================
echo -e "\n${CYAN}[6/6] Downloading VideoMAE v2 for TREPA Loss (~1.5GB)...${NC}"

# Download to main model directory
download_file \
    "$VIDEOMAE_URL" \
    "${MODEL_DIR}/vit_g_hybrid_pt_1200e_ssv2_ft.pth" \
    "VideoMAE v2 (TREPA Loss)"

# Also create local symlink for code that uses relative path
TREPA_LOCAL_DIR="./checkpoints/auxiliary"
mkdir -p "$TREPA_LOCAL_DIR"
if [ -f "${MODEL_DIR}/vit_g_hybrid_pt_1200e_ssv2_ft.pth" ] && [ ! -f "${TREPA_LOCAL_DIR}/vit_g_hybrid_pt_1200e_ssv2_ft.pth" ]; then
    ln -sf "${MODEL_DIR}/vit_g_hybrid_pt_1200e_ssv2_ft.pth" "${TREPA_LOCAL_DIR}/vit_g_hybrid_pt_1200e_ssv2_ft.pth" 2>/dev/null || \
    cp "${MODEL_DIR}/vit_g_hybrid_pt_1200e_ssv2_ft.pth" "${TREPA_LOCAL_DIR}/vit_g_hybrid_pt_1200e_ssv2_ft.pth"
    echo -e "${GREEN}✓${NC} VideoMAE linked to ./checkpoints/auxiliary/"
fi

# ============================================================================
# Verification Summary
# ============================================================================
echo -e "\n${BLUE}============================================================${NC}"
echo -e "${BLUE}                    Setup Verification                       ${NC}"
echo -e "${BLUE}============================================================${NC}"
echo ""

check_file() {
    if [ -f "$1" ]; then
        local size=$(du -h "$1" | cut -f1)
        echo -e "${GREEN}✓${NC} $2 (${size})"
        return 0
    else
        echo -e "${RED}✗${NC} $2 - MISSING!"
        return 1
    fi
}

echo -e "${CYAN}Required Models:${NC}"
check_file "${MODEL_DIR}/netG_base_model_AMP_DS_LPIPS_improved_AdaAT.pth" "DINet Generator (netG)"
check_file "${MODEL_DIR}/netS_model_epoch_10_DS_MSELoss_filtered_youtube.pth" "SyncNet (netS)"
check_file "${MODEL_DIR}/output_graph.pb" "DeepSpeech"
check_file "${MODEL_DIR}/pipnet_resnet18_10x68x32x256_300w.pth" "PIPNet Landmarks"
check_file "${MODEL_DIR}/vit_g_hybrid_pt_1200e_ssv2_ft.pth" "VideoMAE v2 (TREPA)"

echo ""
echo -e "${CYAN}TREPA Local Path:${NC}"
check_file "${TREPA_LOCAL_DIR}/vit_g_hybrid_pt_1200e_ssv2_ft.pth" "VideoMAE v2 (local symlink)"

echo ""
echo -e "${CYAN}Expected Paths in Code:${NC}"
echo "  /app/data/models/lipsync/netG_base_model_AMP_DS_LPIPS_improved_AdaAT.pth"
echo "  /app/data/models/lipsync/netS_model_epoch_10_DS_MSELoss_filtered_youtube.pth"
echo "  /app/data/models/lipsync/output_graph.pb"
echo "  /app/data/models/lipsync/pipnet_resnet18_10x68x32x256_300w.pth"
echo "  /app/data/models/lipsync/vit_g_hybrid_pt_1200e_ssv2_ft.pth  (or ./checkpoints/auxiliary/)"

echo ""
echo -e "${BLUE}============================================================${NC}"
echo -e "${GREEN}Setup Complete!${NC}"
echo -e "${BLUE}============================================================${NC}"
echo ""
echo -e "${CYAN}To run fine-tuning with TREPA loss:${NC}"
echo ""
echo -e "  ${YELLOW}python lipsync_pipeline_optimized_current_yash.py${NC}"
echo ""
echo "Or use the API endpoint for production."
echo ""
