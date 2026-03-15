import numpy as np
np.Inf = np.inf

import pandas as pd
import transtab

# load new visit-level file
df = pd.read_csv("visit_level_transtab.csv")

print(df.columns)
print(df.head())

# keep ID separately
id_df = df[["VISIT_ID"]].copy()

# model input = everything except VISIT_ID
x_df = df.drop(columns=["VISIT_ID"]).copy()

# temporary dummy labels for contrastive training
y_df = pd.DataFrame({"label": [0] * len(x_df)})

# split train / validation
train_idx = x_df.sample(frac=0.8, random_state=42).index
val_idx = x_df.index.difference(train_idx)

trainset = (
    x_df.loc[train_idx].reset_index(drop=True),
    y_df.loc[train_idx].reset_index(drop=True)
)
valset = (
    x_df.loc[val_idx].reset_index(drop=True),
    y_df.loc[val_idx].reset_index(drop=True)
)

# feature types
cat_cols = ["diagnoses_text", "Proc. Code", "City", "State"]
num_cols = [
    "visit_number",
    "prior_visits",
    "Days_Since_Last",
    "prior_same_proc_count",
    "prior_same_dx_count",
    "unique_prior_dx_count",
]
bin_cols = []

# build model
model, collate_fn = transtab.build_contrastive_learner(
    categorical_columns=cat_cols,
    numerical_columns=num_cols,
    binary_columns=bin_cols,
    supervised=False,
    device="cpu",
    num_partition=2
)

training_arguments = {
    "num_epoch": 5,
    "batch_size": 64,
    "lr": 1e-4,
    "eval_metric": "val_loss",
    "eval_less_is_better": True,
    "output_dir": "./checkpoint_tokens"
}

transtab.train(
    model,
    trainset,
    valset,
    collate_fn=collate_fn,
    **training_arguments
)

enc = transtab.build_encoder(
    binary_columns=bin_cols,
    checkpoint="./checkpoint_tokens",
    device="cpu"
)

batch_size = 256
emb_list = []

for start in range(0, len(x_df), batch_size):
    end = min(start + batch_size, len(x_df))
    batch_x = x_df.iloc[start:end].reset_index(drop=True)

    batch_emb = enc(batch_x)

    # make sure it becomes a normal numpy array
    if hasattr(batch_emb, "detach"):
        batch_emb = batch_emb.detach().cpu().numpy()
    elif not isinstance(batch_emb, np.ndarray):
        batch_emb = np.array(batch_emb)

    emb_list.append(batch_emb)
    print(f"Encoded rows {start} to {end}")

emb = np.vstack(emb_list)

print("Embedding shape:", emb.shape)

emb_df = pd.DataFrame(emb)
final_df = pd.concat(
    [id_df.reset_index(drop=True), emb_df.reset_index(drop=True)],
    axis=1
)

final_df.to_csv("visit_embeddings.csv", index=False)
print("Embeddings saved to visit_embeddings.csv")