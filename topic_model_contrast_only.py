import pandas as pd
import torch
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import AutoTokenizer, AutoModel
import torch.nn.functional as F
import pickle
from itertools import combinations
import math
from peft import LoraConfig, get_peft_model, TaskType
from peft import PeftModel
from collections import Counter
from mesh_parse import *
import ast
import random


ablation_config = {
    "use_ancestor_expansion": True,
    "use_depth_weights": True,
    "use_L_MSE": True,
    "use_L_Con": True,
    "use_LoRA": True
}

model_pretrained_name = "BAAI/bge-base-en-v1.5"
# Adaptive hyperparameters based on model type

hyperparams = {
    "LoRA": {"lr": 1e-4, "lambda_value": 0.1, "beta": 0.3},
    "Full": {"lr": 1e-6, "lambda_value": 0.1, "beta": 0.3},
}

# Automatically select config
training_mode = "LoRA" if ablation_config.get("use_LoRA", True) else "Full"
lr = hyperparams[training_mode]["lr"]
lambda_value = hyperparams[training_mode]["lambda_value"]
beta_value = hyperparams[training_mode]["beta"]

print(f"Training mode: {training_mode}, lr={lr}, lambda={lambda_value}, beta={beta_value}")

def get_model_save_name(base_path="./fine_tuned" + model_pretrained_name.split("/")[-1], config=None):
    parts = ["BioHiCL"]
    if not config.get("use_ancestor_expansion", True):
        parts.append("no_ancestor")
    if not config.get("use_depth_weights", True):
        parts.append("no_depth")
    if not config.get("use_L_MSE", True):
        parts.append("no_L_MSE")
    if not config.get("use_L_Con", True):
        parts.append("no_L_Con")
    if not config.get("use_LoRA", False):
        parts.append("no_LoRA")

    model_name = "_".join(parts)
    return f"{base_path}/{model_name}"


filtering_rate = 0.1

# -------------------------
# Data
# -------------------------
df = pd.read_json('data/allMeSH_limitjournals_2016_subset.json')
# print(df.columns)
df = df[df["year"] > 2000]
df = df[["pmid", "meshMajor", "abstractText"]]
def ensure_list(x):
    if isinstance(x, str):
        return ast.literal_eval(x)
    return x
def extract_conclusion_sentences(sentences, section_labels):
    target_sections = {"BACKGROUND", "OBJECTIVE", "OBJECTIVES", "METHODS", "RESULTS", "CONCLUSION", "CONCLUSIONS"}
    return [
        sent
        for sent, labels in zip(sentences, section_labels)
        if any(label.upper() in target_sections for label in labels)
    ]

# def extract_conclusion_sentences(sentences, section_labels):
#     target_sections = {"CONCLUSIONS"}
#     return [
#         sent
#         for sent, labels in zip(sentences, section_labels)
#         if any(label.upper() in target_sections for label in labels)
#     ]

df_conclusions = pd.read_csv("data/predictions.csv")
df_conclusions["text"] = df_conclusions["text"].apply(ensure_list)
df_conclusions["predictions"] = df_conclusions["predictions"].apply(ensure_list)

df_conclusions["conclusion_sentences"] = df_conclusions.apply(
    lambda row: extract_conclusion_sentences(
        row["text"], row["predictions"]
    ),
    axis=1
)

df_conclusions["conclusion_text"] = df_conclusions["conclusion_sentences"].apply(
    lambda x: " ".join(x) if len(x) > 0 else ""
)
df_with_conclusions = df_conclusions[df_conclusions["conclusion_sentences"].map(len) > 0]

df = df.merge(df_with_conclusions, how="right", left_on="pmid", right_on="abs_idx")

df = df[['pmid', 'meshMajor', 'conclusion_text']]

# df['meshMajor'] = df['meshMajor'].apply(ast.literal_eval)

# df = df.sample(n=20000, random_state=42)
df = df.dropna(subset=['meshMajor'])
df = df.sample(n=80000, random_state=42)


from sklearn.preprocessing import MultiLabelBinarizer
device = "cuda" if torch.cuda.is_available() else "cpu"

texts = df['conclusion_text'].tolist()

pickle_path = "mesh_hierarchy.pkl"

def convert_meshMajor_hierarchical(lm):
    return {x: x for x in lm}

# Method 1: Using pandas built-in function
with open(pickle_path, "rb") as f:
    mesh_hierarchy = pickle.load(f)

if ablation_config["use_ancestor_expansion"]:
    df["meshMajor_hierarchical"] = df["meshMajor"].apply(
        lambda x: map_mesh_terms_to_all_levels(mesh_hierarchy, x)
    )
    # Suppose df['meshMajor_hierarchical'] contains lists of hierarchical levels
    level_cols = ["level_1", "level_2", "level_3", "level_4", "level_5",
                  "level_6", "level_7", "level_8", "level_9", "level_10"]

    # Apply the split_terms_by_levels function, then convert the result to a DataFrame
    print("create hierarchical mesh:")
    df_levels = pd.DataFrame(df["meshMajor_hierarchical"].apply(split_terms_by_levels).tolist(),
                             columns=level_cols, index=df.index)

    # Concatenate back to the original df
    df = pd.concat([df, df_levels], axis=1)

    print("identify levels")

    df["hierarchical_labels"] = df["level_3"] + df["level_4"] + df["level_5"] + df["level_6"] + df["level_7"] \
                                + df["level_8"] + df["level_9"] + df["level_10"]
    df["hierarchical_labels"] = df["hierarchical_labels"].apply(lambda x: list(set(x)))
else:
    # Use only original MeSH labels
    df["meshMajor_hierarchical"] = df["meshMajor"].apply(convert_meshMajor_hierarchical)
    df["hierarchical_labels"] = df["meshMajor_hierarchical"]




label_counter = Counter()

for labels in df["hierarchical_labels"]:
    label_counter.update(set(labels))  # use set to count per-document presence

num_docs = len(df)

# Step 2: Keep labels appearing in ≤ 10% of documents
allowed_labels = {
    label for label, count in label_counter.items()
    if count / num_docs <= filtering_rate
}

# Step 3: Filter labels in each sample
df["filtered_hierarchical_labels"] = df["hierarchical_labels"].apply(
    lambda labels: [l for l in labels if l in allowed_labels]
)

# Step 4: Fit MultiLabelBinarizer on filtered labels
mlb = MultiLabelBinarizer()
labels = mlb.fit_transform(df["filtered_hierarchical_labels"])


texts = df["conclusion_text"].tolist()
device = "cuda" if torch.cuda.is_available() else "cpu"

print("mlb finish")


# Construct a name based on ablation flags



def compute_label_weights(mesh_hierarchy, all_labels):
    """
    Compute depth-based weights for MeSH labels using the hierarchy.

    Deeper (more specific) MeSH terms receive higher weights.
    """
    weights = {}

    for label in all_labels:
        # Get all tree numbers for this label
        tree_nums = mesh_hierarchy.get_tree_numbers_by_name(label)

        if not tree_nums:
            weights[label] = 1.0
            continue

        # Depth = number of levels in tree number (e.g., A01.111.222 → depth 3)
        max_depth = max(len(tn.split(".")) for tn in tree_nums)
        weights[label] = math.log(max_depth)
    return weights


all_unique_labels = sorted(mlb.classes_)
print("Number of unique labels: ", len(all_unique_labels))
if ablation_config["use_depth_weights"]:
    label_weight_dict = compute_label_weights(mesh_hierarchy, all_unique_labels)
else:
    label_weight_dict = compute_label_weights(mesh_hierarchy, all_unique_labels)
    # Assign weight = 1.0 to all labels
    label_weight_dict = {l: 1.0 for l in all_unique_labels}

label_weights = torch.tensor(
    [label_weight_dict[l] for l in mlb.classes_],
    dtype=torch.float32
).to(device)

def weighted_label_cosine_similarity(labels, label_weights, eps=1e-8):
    """
    labels: (B, C) multi-hot
    label_weights: (C,)
    """
    weighted = labels * label_weights.unsqueeze(0)
    weighted = weighted / (weighted.norm(dim=1, keepdim=True) + eps)
    return weighted @ weighted.T



tokenizer = AutoTokenizer.from_pretrained(
    model_pretrained_name
)
model = AutoModel.from_pretrained(
    model_pretrained_name
).to(device)

from peft import LoraConfig, get_peft_model

num_layers = model.config.num_hidden_layers
target_layer_ids = [num_layers - 1]

# Build module name patterns for LoRA injection
target_modules = []
for layer_id in target_layer_ids:
    target_modules.extend([
        f"encoder.layer.{layer_id}.attention.self.query",
        f"encoder.layer.{layer_id}.attention.self.value",
    ])

lora_config = LoraConfig(
    task_type=TaskType.FEATURE_EXTRACTION,  # encoder-only model
    r=8,                     # rank (8–16 is typical)
    lora_alpha=16,
    lora_dropout=0.1,
    bias="none"
)

if ablation_config["use_LoRA"]:
    model = get_peft_model(model, lora_config)
else:
    # Train full model (or freeze base if you prefer)
    for p in model.parameters():
        p.requires_grad = True

# model.print_trainable_parameters()



# -------------------------
# Dataset
# -------------------------
class CLSAbstractDataset(Dataset):
    def __init__(
        self,
        texts,
        labels,              # multi-hot tensor or list[list[int]]
        tokenizer,
        max_length=512,
    ):
        """
        Args:
            texts: List[str]
            labels: Tensor or list of multi-hot vectors (N x C)
            mesh_terms: List[List[str]] – MeSH terms per sample
            tokenizer: HuggingFace tokenizer
        """
        self.texts = texts
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        inputs = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "labels": self.labels[idx],          # multi-hot label vector
        }




# -------------------------
# Train / Test split
# -------------------------
train_size = int(0.9 * len(texts))
dataset_train = CLSAbstractDataset(texts[:train_size], labels[:train_size], tokenizer)
dataset_test  = CLSAbstractDataset(texts[train_size:], labels[train_size:], tokenizer)

dataloader_train = DataLoader(dataset_train, batch_size=16,  shuffle=True)
dataloader_test  = DataLoader(dataset_test, batch_size=16)

# -------------------------
# Label-aware cosine loss
# -------------------------
def label_cosine_similarity(labels, eps=1e-8):
    labels = labels.float()
    labels = labels / labels.norm(dim=1, keepdim=True).clamp(min=eps)
    return labels @ labels.T  # (B, B)

def embedding_cosine_similarity(embeddings):
    emb = F.normalize(embeddings, dim=1)
    return emb @ emb.T  # (B, B)

def load_query_doc_normalized_trec_covid(
    test_tsv_path,
    corpus_jsonl_path,
    queries_jsonl_path,
):
    """
    Load query-document pairs and normalize scores to [0, 1].

    Returns:
        sentences1 (List[str])  -> query texts
        sentences2 (List[str])  -> document texts
        labels (torch.Tensor)   -> normalized scores (float32, 0–1)
        df (pd.DataFrame)       -> full DataFrame
    """

    # ---------- Load queries ----------
    queries = {}
    with open(queries_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            queries[str(obj["_id"])] = obj["text"]

    # ---------- Load corpus ----------
    corpus = {}
    with open(corpus_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            corpus[obj["_id"]] = obj["text"]

    # ---------- Load TSV ----------
    df = pd.read_csv(test_tsv_path, sep="\t")
    df.columns = ["query_id", "corpus_id", "score"]

    # ---------- Normalize score to [0,1] ----------
    min_score = df["score"].min()
    max_score = df["score"].max()

    if max_score > min_score:
        df["normalized_score"] = (
            (df["score"] - min_score) / (max_score - min_score)
        )
    else:
        # Edge case: all scores identical
        df["normalized_score"] = 0.0

    # Map texts
    df["sentence1"] = df["query_id"].astype(str).map(queries)
    df["sentence2"] = df["corpus_id"].map(corpus)

    # Drop missing
    df = df.dropna(subset=["sentence1", "sentence2"]).reset_index(drop=True)

    # Prepare outputs
    sentences1 = df["sentence1"].tolist()
    sentences2 = df["sentence2"].tolist()
    labels = torch.tensor(
        df["normalized_score"].tolist(),
        dtype=torch.float32
    )

    return sentences1, sentences2, labels, df


def load_query_doc_normalized_trec_cds(
    test_tsv_path,
    corpus_jsonl_path,
    queries_jsonl_path,
):
    """
    Load query-document pairs and normalize scores to [0, 1].

    Returns:
        sentences1 (List[str])  -> query texts
        sentences2 (List[str])  -> document texts
        labels (torch.Tensor)   -> normalized scores (float32, 0–1)
        df (pd.DataFrame)       -> full DataFrame
    """

    # ---------- Load queries ----------
    queries = {}
    with open(queries_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            queries[str(obj["query_id"])] = obj["text"]

    # ---------- Load corpus ----------
    corpus = {}
    with open(corpus_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            corpus[obj["doc_id"]] = obj["title"]

    # ---------- Load TSV ----------
    df = pd.read_csv(test_tsv_path, sep="\t")
    df.columns = ["query_id", "_", "corpus_id", "score"]

    # ---------- Normalize score to [0,1] ----------
    min_score = df["score"].min()
    max_score = df["score"].max()

    if max_score > min_score:
        df["normalized_score"] = (
            (df["score"] - min_score) / (max_score - min_score)
        )
    else:
        # Edge case: all scores identical
        df["normalized_score"] = 0.0

    # Map texts
    df["sentence1"] = df["query_id"].astype(str).map(queries)
    df["sentence2"] = df["corpus_id"].map(corpus)

    # Drop missing
    df = df.dropna(subset=["sentence1", "sentence2"]).reset_index(drop=True)

    # Prepare outputs
    sentences1 = df["sentence1"].tolist()
    sentences2 = df["sentence2"].tolist()
    labels = torch.tensor(
        df["normalized_score"].tolist(),
        dtype=torch.float32
    )

    return sentences1, sentences2, labels, df
def label_aware_cosine_loss(embeddings, labels, label_weights, temperature=0.1):
    emb_sim = embedding_cosine_similarity(embeddings) / temperature
    lbl_sim = weighted_label_cosine_similarity(labels, label_weights)

    mask = ~torch.eye(emb_sim.size(0), device=emb_sim.device).bool()
    emb_sim = emb_sim[mask]
    lbl_sim = lbl_sim[mask]

    valid_mask = lbl_sim > beta_value
    emb_sim = emb_sim[valid_mask]
    lbl_sim = lbl_sim[valid_mask]

    loss = F.mse_loss(emb_sim, lbl_sim)

    if loss > 0:
        return loss
    return torch.tensor(0.0, device=device)

import torch
import torch.nn.functional as F

def contrastive_loss_fast(
    current_logits,
    current_labels,
    label_weights,
    device
):
    """
    Hierarchy-aware contrastive loss.

    Args:
        current_logits: (B, D) embedding vectors
        current_labels: (B, C) multi-hot label matrix
        label_weights:  (C,) depth-based MeSH weights
    """

    current_logits = current_logits.to(device)
    current_labels = current_labels.to(device).float()
    label_weights = label_weights.to(device)

    # -------------------------------
    # Filter unused label dimensions
    # -------------------------------
    col_mask = current_labels.sum(dim=0) > 0
    if col_mask.sum() == 0:
        return torch.tensor(0.0, device=device)

    labels = current_labels[:, col_mask]
    weights = label_weights[col_mask]


    # -------------------------------
    # Cosine similarity (embeddings)
    # -------------------------------
    emb = F.normalize(current_logits, dim=1)
    sim = emb @ emb.T                      # (N × N)

    # -------------------------------
    # Hierarchy-aware label similarity
    # -------------------------------
    # weighted label overlap
    weighted_labels = labels * weights.unsqueeze(0)
    label_sim = weighted_labels @ weighted_labels.T

    # Normalize label similarity
    label_sim = label_sim / (label_sim.max() + 1e-8)

    # -------------------------------
    # Positive / negative masks
    # -------------------------------
    pos_mask = label_sim > beta_value
    eye = torch.eye(pos_mask.size(0), device=device).bool()
    pos_mask = pos_mask & (~eye)

    if pos_mask.sum() == 0:
        return torch.tensor(0.0, device=device)

    neg_mask = label_sim == 0
    eye = torch.eye(neg_mask.size(0), device=device).bool()
    neg_mask = neg_mask & (~eye)

    if neg_mask.sum() == 0:
        return torch.tensor(0.0, device=device)

    # -------------------------------
    # Contrastive objective
    # -------------------------------
    exp_sim = torch.exp(sim)

    pos_term = exp_sim * label_sim * pos_mask
    neg_term = exp_sim * neg_mask

    numerator = pos_term.sum(dim=1)
    denominator = numerator + neg_term.sum(dim=1)

    valid = numerator > 0
    loss = -torch.log(numerator[valid] / denominator[valid])
    return loss.mean()


import json
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

# -------------------------
# Load MedNLI data
# -------------------------

import json
import pandas as pd
import torch


def load_query_doc_binary(
    test_tsv_path,
    corpus_jsonl_path,
    queries_jsonl_path,
    positive_threshold=0,
):
    """
    Load query-document pairs and convert to binary labels.

    Args:
        test_tsv_path (str)
        corpus_jsonl_path (str)
        queries_jsonl_path (str)
        positive_threshold:
            score > threshold → 1
            score <= threshold → 0

    Returns:
        sentences1 (List[str])  -> query texts
        sentences2 (List[str])  -> document texts
        labels (torch.Tensor)   -> binary labels (float32)
        df (pd.DataFrame)       -> full DataFrame
    """

    # ---------- Load queries ----------
    queries = {}
    with open(queries_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            queries[str(obj["_id"])] = obj["text"]

    # ---------- Load corpus ----------
    corpus = {}
    with open(corpus_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            corpus[obj["_id"]] = obj["text"]

    # ---------- Load TSV ----------
    df = pd.read_csv(test_tsv_path, sep="\t")
    df.columns = ["query_id", "corpus_id", "score"]

    # Convert to binary label
    df["binary_label"] = (df["score"] > positive_threshold).astype(int)

    # Map text
    df["sentence1"] = df["query_id"].astype(str).map(queries)
    df["sentence2"] = df["corpus_id"].map(corpus)

    # Remove missing mappings
    df = df.dropna(subset=["sentence1", "sentence2"]).reset_index(drop=True)

    # Prepare outputs
    sentences1 = df["sentence1"].tolist()
    sentences2 = df["sentence2"].tolist()
    labels = torch.tensor(df["binary_label"].tolist(), dtype=torch.float32)

    return sentences1, sentences2, labels, df

def load_mednli_binary(jsonl_path):
    """
    Load MedNLI data from a .jsonl file and convert to binary labels.

    Args:
        jsonl_path (str): Path to the MedNLI .jsonl file.

    Returns:
        sentences1 (List[str]): Sentence1 texts
        sentences2 (List[str]): Sentence2 texts
        labels (torch.Tensor): Binary labels (1 = entailment, 0 = non-entailment)
        df (pd.DataFrame): Full DataFrame
    """
    data_list = []

    with open(jsonl_path, "r") as f:
        for line in f:
            data = json.loads(line.strip())
            # Binary label: entailment=1, others=0
            data["binary_label"] = 1 if data["gold_label"] == "entailment" else 0
            data_list.append(data)

    df = pd.DataFrame(data_list)
    sentences1 = df["sentence1"].tolist()
    sentences2 = df["sentence2"].tolist()
    labels = torch.tensor(df["binary_label"].tolist(), dtype=torch.float32)
    return sentences1, sentences2, labels, df


# -------------------------
# Dataset class
# -------------------------
class MedNLIDataset(Dataset):
    def __init__(self, sentences1, sentences2, labels, tokenizer, max_length=256):
        self.sentences1 = sentences1
        self.sentences2 = sentences2
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sentences1)

    def __getitem__(self, idx):
        # Encode sentence1
        inputs1 = self.tokenizer(
            self.sentences1[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        # Encode sentence2
        inputs2 = self.tokenizer(
            self.sentences2[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            "input_ids1": inputs1["input_ids"].squeeze(0),
            "attention_mask1": inputs1["attention_mask"].squeeze(0),
            "input_ids2": inputs2["input_ids"].squeeze(0),
            "attention_mask2": inputs2["attention_mask"].squeeze(0),
            "labels": self.labels[idx]
        }


# -------------------------
# Cosine similarity loss for MedNLI
# -------------------------
import torch
import torch.nn.functional as F

import torch
import torch.nn.functional as F

def mednli_binary_cosine_loss(
        emb1,
        emb2,
        labels,
        pos_margin=0.2,
        neg_margin=0.6,
        eps=1e-8,
):
    """
    Contrastive cosine loss with cross-sample negatives.

    Diagonal pairs (i,i):
        supervised by labels (1=positive, 0=negative)

    Off-diagonal pairs (i,j, i≠j):
        always treated as negatives
    """

    B = emb1.size(0)

    assert pos_margin < neg_margin

    emb1 = F.normalize(emb1, p=2, dim=1, eps=eps)
    emb2 = F.normalize(emb2, p=2, dim=1, eps=eps)

    # Full similarity matrix (B, B)
    sim_matrix = torch.matmul(emb1, emb2.t())
    dist_matrix = 1.0 - sim_matrix

    labels = labels.float()

    # -------------------------
    # Diagonal mask
    # -------------------------
    diag_mask = torch.eye(B, device=emb1.device)

    # Positive diagonal entries
    pos_loss = (
            labels * F.relu(dist_matrix.diag() - pos_margin).pow(2)
    )

    # Negative diagonal entries
    neg_diag_loss = (
            (1 - labels) * F.relu(neg_margin - dist_matrix.diag()).pow(2)
    )

    # -------------------------
    # Cross-sample negatives (off-diagonal)
    # -------------------------
    off_diag_mask = 1 - diag_mask

    neg_cross_violation = F.relu(neg_margin - dist_matrix) * off_diag_mask
    neg_cross_loss = neg_cross_violation.pow(2).sum() / (B * (B - 1))

    # Combine
    loss = pos_loss.mean() + neg_diag_loss.mean()

    return loss
# Example usage
# Load MedNLI
mednli_path = "data/mli_dev_v1.jsonl"
sentences1, sentences2, mednli_labels, mednli_df = load_mednli_binary(mednli_path)

# Load retrieval dataset (normalized 0-1)
# retrieval_dataset = "trec-covid-beir"
# sentences1_retrieval, sentences2_retrieval, retrieval_labels, retrieval_df = load_query_doc_normalized_trec_covid(
#     f"datasets/{retrieval_dataset}/qrels/test.tsv",
#     f"datasets/{retrieval_dataset}/corpus.jsonl",
#     f"datasets/{retrieval_dataset}/queries.jsonl"
# )


sentences1_retrieval, sentences2_retrieval, retrieval_labels, retrieval_df = load_query_doc_normalized_trec_cds(
    f"datasets/trec_ct_fast_small_qrels.tsv",
    f"datasets/trec_ct_fast_small_docs.jsonl",
    f"datasets/trec_ct_fast_small_queries.jsonl"
)

# Convert tensors to lists for extending
mednli_labels_list = mednli_labels.tolist()
retrieval_labels_list = retrieval_labels.tolist()

sample_size = 2000

# Sample MedNLI
mednli_indices = random.sample(range(len(sentences1)), min(sample_size, len(sentences1)))
sentences1_mednli_sampled = [sentences1[i] for i in mednli_indices]
sentences2_mednli_sampled = [sentences2[i] for i in mednli_indices]
mednli_labels_sampled = [mednli_labels_list[i] for i in mednli_indices]

# Sample retrieval dataset
retrieval_indices = random.sample(range(len(sentences1_retrieval)), min(sample_size, len(sentences1_retrieval)))
sentences1_retrieval_sampled = [sentences1_retrieval[i] for i in retrieval_indices]
sentences2_retrieval_sampled = [sentences2_retrieval[i] for i in retrieval_indices]
retrieval_labels_sampled = [retrieval_labels_list[i] for i in retrieval_indices]

# -------------------------
# Concatenate the sampled lists
sentences1_combined = sentences1_mednli_sampled + sentences1_retrieval_sampled
sentences2_combined = sentences2_mednli_sampled + sentences2_retrieval_sampled
labels_combined = mednli_labels_sampled + retrieval_labels_sampled

# Convert labels to tensor
labels_combined = torch.tensor(labels_combined, dtype=torch.float32)

# -------------------------
# Build dataset and dataloader
mednli_dataset = MedNLIDataset(sentences1_combined, sentences2_combined, labels_combined, tokenizer, max_length=256)
dataloader_mednli = DataLoader(mednli_dataset, batch_size=16, shuffle=True)


# -------------------------
# Optimizer
# -------------------------
# optimizer = torch.optim.Adam(
#     model.parameters(),  # now only LoRA params are trainable
#     lr=1e-4  # LoRA can safely use higher LR
# )

from torch.optim import AdamW

if ablation_config["use_LoRA"]:
    lr = 1e-4
else:
    lr = 1e-6   # critical fix

optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)



# save_path = ("./fine_tuned_lora")

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable params: {trainable:,} / {total:,}")

best_val_loss = float("inf")
step_counter = 0
validate_every = 10  # steps

for epoch in range(1):
    model.train()
    train_loss = 0

    for batch in tqdm(dataloader_train, desc=f"Epoch {epoch+1}"):

        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = outputs.last_hidden_state[:, 0, :]

        loss = contrastive_loss_fast(
            current_logits=cls_emb,
            current_labels=labels,
            label_weights=label_weights,
            device=device
        ) if ablation_config["use_L_Con"] else 0.0

        loss_2 = label_aware_cosine_loss(
            embeddings=cls_emb,
            labels=labels,
            label_weights=label_weights
        ) if ablation_config["use_L_MSE"] else 0.0

        loss = lambda_value * loss + (1 - lambda_value) * loss_2
        if loss > 0:
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        else:
            continue

        step_counter += 1
        # -------------------------
        # Evaluate every validate_every steps
        # -------------------------
        if step_counter % validate_every == 0:
            print("start eval")
            model.eval()
            val_loss_mednli = 0

            with torch.no_grad():
                for val_batch in tqdm(dataloader_mednli, desc="MedNLI Eval"):
                    # Separate sentence embeddings
                    input_ids1 = val_batch["input_ids1"].to(device)
                    attention_mask1 = val_batch["attention_mask1"].to(device)
                    input_ids2 = val_batch["input_ids2"].to(device)
                    attention_mask2 = val_batch["attention_mask2"].to(device)
                    batch_labels = val_batch["labels"].to(device).float()

                    # Get embeddings for sentence1
                    outputs1 = model(input_ids=input_ids1, attention_mask=attention_mask1)
                    emb1 = outputs1.last_hidden_state[:, 0, :]  # CLS embedding

                    # Get embeddings for sentence2
                    outputs2 = model(input_ids=input_ids2, attention_mask=attention_mask2)
                    emb2 = outputs2.last_hidden_state[:, 0, :]  # CLS embedding

                    # Cosine similarity-based loss
                    loss_med = mednli_binary_cosine_loss(emb1, emb2, batch_labels)
                    val_loss_mednli += loss_med.item()

            avg_val_loss = val_loss_mednli / len(dataloader_mednli)
            print(f"Step {step_counter} MedNLI Val Loss: {avg_val_loss:.4f}")
            print("avg_val_loss:", avg_val_loss)
            # -------------------------
            # Checkpointing
            # -------------------------
            save_path = get_model_save_name(config=ablation_config)

            # if avg_val_loss < best_val_loss:

            save_path = get_model_save_name(config=ablation_config)

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                model.save_pretrained(save_path)
                tokenizer.save_pretrained(save_path)

                if ablation_config.get("use_LoRA", True):
                    # Choose the model type based on checkpoint
                    model_name = model_pretrained_name  # if your LoRA was trained on base
                    # model_name = "BAAI/bge-large-en-v1.5"  # only if training new LoRA from scratch
                    base_model = AutoModel.from_pretrained(model_name)
                    peft_model = PeftModel.from_pretrained(base_model, save_path)
                    merged_model = peft_model.merge_and_unload()
                    merged_model.save_pretrained(save_path)
                    print(f"✅ Model saved (full model): {save_path}")


                else:
                    # Non-LoRA model: already saved, just print message
                    print(f"✅ Model saved (full/frozen model, no LoRA): {save_path}")


