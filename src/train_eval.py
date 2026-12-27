import os, math, random, numpy as np, torch, torch.nn as nn
from collections import defaultdict
from er2alm import ER2ALMModel

def load_data(path):
    user_records = defaultdict(list)
    users, items = set(), set()
    with open(path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 4:
                u, i, r, t = int(parts[0]), int(parts[1]), float(parts[2]), int(parts[3])
                user_records[u].append((t, i, r))
                users.add(u)
                items.add(i)
    train_data, test_data = [], {}
    for u, records in user_records.items():
        records.sort(key=lambda x: x[0])
        test_data[u] = records[-1][1]
        for t, i, r in records[:-1]:
            train_data.append((u, i, 1.0 if r >= 3.0 else 0.0))
    return train_data, test_data, max(users), max(items), user_records

def evaluate(model, test_data, user_records, num_items, device):
    model.eval()
    hits, ndcgs = [], []
    with torch.no_grad():
        for u, pos_item in test_data.items():
            interacted = {rec[1] for rec in user_records[u]}
            negatives = []
            while len(negatives) < 99:
                cand = random.randint(1, num_items)
                if cand not in interacted: negatives.append(cand)
            cands = [pos_item] + negatives
            u_t = torch.tensor([u] * 100, dtype=torch.long, device=device)
            i_t = torch.tensor(cands, dtype=torch.long, device=device)
            scores = model(u_t, i_t).cpu().numpy()
            ranked_idx = np.argsort(scores)[::-1]
            pos_rank = np.where(ranked_idx == 0)[0][0]
            if pos_rank < 10:
                hits.append(1.0)
                ndcgs.append(1.0 / math.log2(pos_rank + 2))
            else:
                hits.append(0.0)
                ndcgs.append(0.0)
    return np.mean(hits), np.mean(ndcgs)

def run():
    torch.manual_seed(42); random.seed(42); np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    train_data, test_data, num_users, num_items, user_records = load_data('data/u.data')
    print(f'Users: {num_users} | Items: {num_items} | Train: {len(train_data)} | Test: {len(test_data)}')
    model = ER2ALMModel(num_users, num_items, embed_dim=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()
    os.makedirs('checkpoints', exist_ok=True)
    batch_size = 256
    print('Starting training...')
    for ep in range(1, 6):
        model.train()
        random.shuffle(train_data)
        total_loss = 0.0
        for i in range(0, len(train_data), batch_size):
            batch = train_data[i:i + batch_size]
            u = torch.tensor([x[0] for x in batch], dtype=torch.long, device=device)
            item = torch.tensor([x[1] for x in batch], dtype=torch.long, device=device)
            y = torch.tensor([x[2] for x in batch], dtype=torch.float, device=device)
            optimizer.zero_grad()
            preds = model(u, item)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        hit, ndcg = evaluate(model, test_data, user_records, num_items, device)
        print(f'Epoch {ep:02d} | Loss: {total_loss/len(train_data):.4f} | Hit@10: {hit:.4f} | NDCG@10: {ndcg:.4f}')
    torch.save(model.state_dict(), 'checkpoints/er2alm_weights.pt')
    print('Model checkpoint saved to checkpoints/er2alm_weights.pt')

if __name__ == '__main__':
    run()
