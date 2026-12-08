import os
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, EsmModel

# Relocate the whole project by setting RPMASANLE_ROOT.
PROJ = os.environ.get("RPMASANLE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(PROJ, "data")
OUT_ROOT = os.path.join(PROJ, "outputs")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(DATA_ROOT, "final_sampled_data_GISAID.csv")

OUTPUT_DIR = os.path.join(OUT_ROOT, "features_output_GISAID")
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Local ESM-2 model path
MODEL_DIR = os.path.join(DATA_ROOT, "esm2_model")

# 2. Hardware and GPU memory configuration
# GPU memory setting: 8 fits most GPUs; 16 or 32 for larger memory
BATCH_SIZE = 8

# Check the GPU environment
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_features():
    print("=" * 50)
    print("ESM-2 protein language model feature extraction (GISAID local-only mode)")
    print("=" * 50)
    print(f"Compute device: {device}")

    # 1. Load the model and tokenizer from a local directory
    if not os.path.exists(MODEL_DIR):
        print(f" error: local model directory not found: {MODEL_DIR}; check the directory layout.")
        return

    print(f"-> loading the ESM-2 model from the local path: {MODEL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = EsmModel.from_pretrained(MODEL_DIR)
    model.to(device)
    model.eval()  # evaluation mode: Dropout disabled so features stay deterministic

    # 2. Load the cleaned GISAID data
    if not os.path.exists(INPUT_FILE):
        print(f" error: sampled file not found: {INPUT_FILE}; check whether the previous cleaning step ran successfully.")
        return

    df = pd.read_csv(INPUT_FILE)
    print(f"-> loaded GISAID data: {len(df)} records")

    # Host label mapping for the downstream classification model
    host_map = {'human': 0, 'swine': 1, 'avian': 2}

    # 3. Extract features per domain
    for domain_name in ['source', 'target']:
        domain_df = df[df['domain'] == domain_name].copy()
        if domain_df.empty:
            continue

        print(f"\n>> extracting features for domain [{domain_name}] ({len(domain_df)} records in this subset)...")

        sequences = domain_df['sequence'].tolist()
        labels = [host_map[h.lower()] for h in domain_df['host'].tolist()]

        all_embeddings = []

        # 4. Batched forward pass
        for i in tqdm(range(0, len(sequences), BATCH_SIZE), desc=f"Processing {domain_name}"):
            batch_seqs = sequences[i: i + BATCH_SIZE]

            # Tokenize, pad and truncate. Maximum length is 602 (600 residues plus the cls and eos tokens)
            inputs = tokenizer(
                batch_seqs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=602
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)

                # Last hidden state: shape [Batch, Length, Hidden_Dim]
                last_hidden_states = outputs.last_hidden_state

                # Exact mean pooling that uses the attention mask so padding positions are ignored
                attention_mask = inputs['attention_mask']
                mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_states.size()).float()

                sum_embeddings = torch.sum(last_hidden_states * mask_expanded, 1)
                sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
                batch_mean_embeddings = sum_embeddings / sum_mask

                all_embeddings.append(batch_mean_embeddings.cpu())

        # 5. Concatenate and persist to a .pt file
        features_tensor = torch.cat(all_embeddings, dim=0)
        labels_tensor = torch.tensor(labels)

        # Save to the GISAID output directory
        output_path = os.path.join(OUTPUT_DIR, f"{domain_name}_features.pt")
        torch.save({
            'features': features_tensor,
            'labels': labels_tensor
        }, output_path)

        print(f"[{domain_name}] domain feature extraction finished")
        print(f"-> feature matrix shape: {features_tensor.shape} (samples, feature dimension)")
        print(f"-> feature file saved to: {output_path}")

    print("\n all GISAID feature extraction tasks finished")


if __name__ == "__main__":
    extract_features()