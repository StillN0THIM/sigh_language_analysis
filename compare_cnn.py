import os
import argparse
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import seaborn as sns

# ---------- Simple CNN ----------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes, embedding_size=128):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)

        # compute flattened size for input 128x128
        self._to_linear = 64 * 32 * 32  # assuming input 128x128 after two pools
        self.fc1 = nn.Linear(self._to_linear, embedding_size)  # embedding
        self.fc_out = nn.Linear(embedding_size, num_classes)

    def forward(self, x, return_embedding=False):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        emb = F.relu(self.fc1(x))
        out = self.fc_out(emb)
        if return_embedding:
            return emb
        return out

# ---------- Utilities ----------
def extract_embeddings(model, loader, device):
    model.eval()
    emb_list = []
    labels_list = []
    paths_list = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            emb = model(images, return_embedding=True)
            emb = emb.cpu().numpy()
            emb_list.append(emb)
            labels_list.append(labels.numpy())
    embeddings = np.vstack(emb_list)
    labels = np.hstack(labels_list)
    return embeddings, labels

def compute_label_centroids(embeddings, labels, class_names):
    centroids = {}
    for i, cname in enumerate(class_names):
        idx = np.where(labels == i)[0]
        if idx.size == 0:
            centroids[cname] = np.zeros((embeddings.shape[1],), dtype=float)
        else:
            centroids[cname] = embeddings[idx].mean(axis=0)
    return centroids

def plot_heatmap(sim_mat, labels_a, labels_b, out_path):
    plt.figure(figsize=(max(6, len(labels_b)*0.5), max(4, len(labels_a)*0.4)))
    sns.heatmap(sim_mat, xticklabels=labels_b, yticklabels=labels_a, annot=True, fmt=".2f", cmap="vlag")
    plt.xlabel("Dataset B labels")
    plt.ylabel("Dataset A labels")
    plt.title("Cosine similarity between label centroids (A -> B)")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_tsne(emb_a, lab_a, emb_b, lab_b, classes_a, classes_b, out_path, sample_per_class=200):
    # sample to keep t-SNE small
    def sample_embeddings(emb, lab, max_per):
        Xs, ys = [], []
        for l in np.unique(lab):
            idx = np.where(lab==l)[0]
            sel = idx if len(idx) <= max_per else np.random.choice(idx, max_per, replace=False)
            Xs.append(emb[sel])
            ys.append([l]*len(sel))
        return np.vstack(Xs), np.hstack(ys)

    Xa, ya = sample_embeddings(emb_a, lab_a, sample_per_class)
    Xb, yb = sample_embeddings(emb_b, lab_b, sample_per_class)

    X = np.vstack([Xa, Xb])
    ys = np.hstack([ya, yb])
    origin = np.hstack([["A"]*len(Xa), ["B"]*len(Xb)])

    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
    X2 = tsne.fit_transform(X)

    plt.figure(figsize=(10, 7))
    # color by label but mark origin by marker
    unique_labels = np.unique(ys)
    palette = plt.cm.get_cmap("tab20", len(unique_labels))
    for i, lbl in enumerate(unique_labels):
        idx = np.where(ys == lbl)[0]
        # points from A
        idxA = idx[origin[idx]=="A"]
        idxB = idx[origin[idx]=="B"]
        plt.scatter(X2[idxA,0], X2[idxA,1], marker='o', s=15, label=f"A:{lbl}", alpha=0.7, color=palette(i))
        plt.scatter(X2[idxB,0], X2[idxB,1], marker='x', s=20, label=f"B:{lbl}", alpha=0.7, color=palette(i))
    plt.title("t-SNE of embeddings (A circles, B crosses)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small', ncol=1)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

# ---------- Main ----------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # transforms
    transform = transforms.Compose([
        transforms.Resize((128,128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    # datasets
    dataset_a = datasets.ImageFolder(args.data_a, transform=transform)
    dataset_b = datasets.ImageFolder(args.data_b, transform=transform)

    print("Dataset A classes:", dataset_a.classes)
    print("Dataset B classes:", dataset_b.classes)

    loader_a = DataLoader(dataset_a, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    loader_a_eval = DataLoader(dataset_a, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    loader_b = DataLoader(dataset_b, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # model
    model = SimpleCNN(num_classes=len(dataset_a.classes), embedding_size=args.embedding_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # training loop (train on Dataset A)
    print("Training on Dataset A ...")
    model.train()
    for epoch in range(args.epochs):
        running_loss = 0.0
        for images, labels in loader_a:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        epoch_loss = running_loss / len(dataset_a)
        print(f"Epoch [{epoch+1}/{args.epochs}] loss: {epoch_loss:.4f}")

    # save model
    os.makedirs(args.out_dir, exist_ok=True)
    model_path = os.path.join(args.out_dir, "cnn_model_A.pth")
    torch.save(model.state_dict(), model_path)
    print("Saved model:", model_path)

    # extract embeddings for both datasets
    print("Extracting embeddings for Dataset A ...")
    emb_a, lab_a = extract_embeddings(model, loader_a_eval, device)
    print("Extracting embeddings for Dataset B ...")
    emb_b, lab_b = extract_embeddings(model, loader_b, device)

    # compute centroids
    cent_a = compute_label_centroids(emb_a, lab_a, dataset_a.classes)
    cent_b = compute_label_centroids(emb_b, lab_b, dataset_b.classes)

    # build similarity matrix (A_labels x B_labels)
    Ca = np.vstack([cent_a[c] for c in dataset_a.classes])
    Cb = np.vstack([cent_b[c] for c in dataset_b.classes])
    sim = cosine_similarity(Ca, Cb)  # shape (len(A_classes), len(B_classes))

    heat_path = os.path.join(args.out_dir, "centroid_similarity_heatmap.png")
    plot_heatmap(sim, dataset_a.classes, dataset_b.classes, heat_path)
    print("Saved heatmap to:", heat_path)

    # cross-dataset classifier (train on A embeddings -> test on B)
    print("Running cross-dataset classifier (train on A embeddings -> test on B)...")
    # standardize
    scaler = StandardScaler().fit(emb_a)
    X_train = scaler.transform(emb_a)
    X_test = scaler.transform(emb_b)
    y_train = lab_a
    y_test = lab_b

    clf = LogisticRegression(max_iter=1000, multi_class='multinomial', solver='saga')
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Cross-dataset accuracy (A->B): {acc:.4f}")
    print(classification_report(y_test, preds, zero_division=0))

    # t-SNE plot
    tsne_path = os.path.join(args.out_dir, "tsne_embeddings.png")
    print("Computing t-SNE (this may take a while depending on dataset size)...")
    plot_tsne(emb_a, lab_a, emb_b, lab_b, dataset_a.classes, dataset_b.classes, tsne_path, sample_per_class=args.tsne_sample)
    print("Saved t-SNE to:", tsne_path)

    print("Done. Outputs saved in", args.out_dir)

# ---------- CLI ----------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_a", type=str, required=True, help="Path to Dataset_A (folder per class).")
    parser.add_argument("--data_b", type=str, required=True, help="Path to Dataset_B (folder per class).")
    parser.add_argument("--out_dir", type=str, default="outputs", help="Where to save models/plots.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embedding_size", type=int, default=128)
    parser.add_argument("--tsne_sample", type=int, default=200, help="Max samples per label for t-SNE.")
    args = parser.parse_args()
    main(args)