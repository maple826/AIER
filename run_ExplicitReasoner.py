import argparse
import json
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from FlagEmbedding import FlagModel
from sklearn.model_selection import train_test_split
from retrievers import calculate_retrieval_metrics
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from tqdm import tqdm



class EmbeddingDataset(Dataset):
    def __init__(self, x_data, y_data):
        self.x = x_data
        self.y = y_data
        assert self.x.shape == self.y.shape,
        self.n_samples, self.dim = self.x.shape

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.x[idx]).float(),
            torch.from_numpy(self.y[idx]).float()
        )


class Model(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_num):
        super().__init__()
        self.net = nn.Sequential()
        
        if layer_num == 1:
            self.net.append(nn.Linear(input_dim, hidden_dim[0]))
            self.net.append(nn.Tanh())
        else:
            self.net.append(nn.Linear(input_dim, hidden_dim[0]))
            self.net.append(nn.Tanh())
            
            for _ in range(1, layer_num):
                self.net.append(nn.Linear(hidden_dim[_ - 1], hidden_dim[_]))
                self.net.append(nn.Tanh())
        
        self.net.append(nn.Linear(hidden_dim[-1], input_dim))

    def forward(self, x):
        return self.net(x)

def create_datasets(original_path, target_path, train_ratio=0.8, valid_ratio=0.1, test_ratio=0.1, random_state=42):
    x_full = np.concatenate([np.load(original_path_) for original_path_ in original_path], axis=0)
    y_full = np.concatenate([np.load(target_path_) for target_path_ in target_path], axis=0)
    
    assert abs(train_ratio + valid_ratio + test_ratio - 1.0) < 1e-6,
    
    x_temp, x_test, y_temp, y_test = train_test_split(
        x_full, y_full, test_size=test_ratio, random_state=random_state
    )
    
    valid_size = valid_ratio / (train_ratio + valid_ratio)
    x_train, x_valid, y_train, y_valid = train_test_split(
        x_temp, y_temp, test_size=valid_size, random_state=random_state
    )
    
    train_dataset = EmbeddingDataset(x_train, y_train)
    valid_dataset = EmbeddingDataset(x_valid, y_valid)
    test_dataset = EmbeddingDataset(x_test, y_test)
    
    return train_dataset, valid_dataset, test_dataset

def train_model(model, train_loader, valid_loader, device, epochs=20, lr=1e-3, patience=5):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    best_valid_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(1, epochs+1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        
        avg_train_loss = train_loss / len(train_loader.dataset)
        
        model.eval()
        valid_loss = 0.0
        with torch.no_grad():
            for xb, yb in valid_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                loss = criterion(pred, yb)
                valid_loss += loss.item() * xb.size(0)
        
        avg_valid_loss = valid_loss / len(valid_loader.dataset)
        
        # 打印训练进度
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:2d}/{epochs} — Train Loss: {avg_train_loss:.6f} — Valid Loss: {avg_valid_loss:.6f}")
    
    return model, best_valid_loss

def get_embedding_model(embedding_model):
    if embedding_model in ['bge-m3', 'bge-large-en-v1.5']:
        emb_model = FlagModel(embedding_model, use_fp16=False)
    elif embedding_model == 'ReasonIR-8B':
        model_kwargs = {"torch_dtype": "auto"}
        emb_model = SentenceTransformer("./ReasonIR-8B", trust_remote_code=True, model_kwargs=model_kwargs)
    elif embedding_model in ['Qwen3-Embedding-0.6B', 'Qwen3-Embedding-4B', 'Diver-Retriever-0.6B', 'Diver-Retriever-4B']:
        emb_model = SentenceTransformer(embedding_model)
    return emb_model

def save_training_embedding(emb_model, rewrite_llm, embedding_model):
    if os.path.isfile(f'BRIGHT/stackexchange-{rewrite_llm}/{embedding_model}/all_embs.npy'):
        pass

    else:
        rewrite_path = f'BRIGHT/stackexchange-{rewrite_llm}/all.jsonl'
        with open(rewrite_path, 'r') as f:
            rewrite_data = [json.loads(line)['rewrite_query'] for line in f]
        rewrite_emb = []
        for i in tqdm(rewrite_data):
            if len(i) > 4096:
                i = i[:4096]
            if embedding_model in ['bge-m3', 'bge-large-en-v1.5']:
                rewrite_emb.append(emb_model.encode(i))
            else:
                rewrite_emb.append(emb_model.encode(i, prompt_name="query"))
        rewrite_emb = np.array(rewrite_emb)
        if not os.path.exists(f'BRIGHT/stackexchange-{rewrite_llm}/{embedding_model}'):
            os.makedirs(f'BRIGHT/stackexchange-{rewrite_llm}/{embedding_model}')
        np.save(f'BRIGHT/stackexchange-{rewrite_llm}/{embedding_model}/all_embs.npy', rewrite_emb)

    if os.path.isfile(f'BRIGHT/stackexchange/{embedding_model}/all_embs.npy'):
        pass
    else:
        original_path = f'BRIGHT/stackexchange/all.jsonl'
        with open(original_path, 'r') as f:
            original_data = [json.loads(line)['rewrite_query'] for line in f]
        original_emb = []
        for i in tqdm(original_data):
            if len(i) > 4096:
                i = i[:4096]
            if embedding_model in ['bge-m3', 'bge-large-en-v1.5']:
                original_emb.append(emb_model.encode(i))
            else:
                original_emb.append(emb_model.encode(i, prompt_name="query"))

        original_emb = np.array(original_emb)
        if not os.path.exists(f'BRIGHT/stackexchange/{embedding_model}'):
            os.makedirs(f'BRIGHT/stackexchange/{embedding_model}')
        np.save(f'BRIGHT/stackexchange/{embedding_model}/all_embs.npy', original_emb)




if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--rewrite_llm', type=str, default="deepseekv32")
    parser.add_argument('--embedding_model', type=str, default='bge-m3')
    parser.add_argument('--save_dir', type=str, default="./emb2emb_models")
    parser.add_argument('--layer_num', type=int, default=2)
    args = parser.parse_args()

    print(f'Rewrite LLM:{args.rewrite_llm}, Embedding Model:{args.embedding_model}')

    embedding_model = args.embedding_model
    rewrite_llm = args.rewrite_llm
    save_dir = args.save_dir
    layer_num = args.layer_num

    emb_model = get_embedding_model(embedding_model)

    save_training_embedding(emb_model, rewrite_llm, embedding_model)

    batch_size = 64
    save_dir = "./emb2emb_models"
    layer_num = 2
    epochs = 50
    lr = 5e-4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ratio4bright = 0.7
    tasks = ['biology','earth_science','economics','pony','psychology','robotics',
                                 'stackoverflow','sustainable_living','aops','leetcode','theoremqa_theorems',
                                 'theoremqa_questions']
    all_examples = load_dataset('./BRIGHT', 'examples', cache_dir='cache')
    all_doc_pairs = load_dataset('./BRIGHT', 'documents', cache_dir='cache')

    all_examples_rewrite = {}
    for task in tasks:
        all_examples_rewrite[task] = []
    path = f'BRIGHT/bright-{rewrite_llm}/all.jsonl'
    with open(path, 'r') as f:
        for line in f:
            example = json.loads(line)
            all_examples_rewrite[example['task']].append(example)

    original_path2 = f'BRIGHT/bright/{embedding_model}-{train_ratio4bright}/train_embs.npy'
    target_path2 = f'BRIGHT/bright-{rewrite_llm}/{embedding_model}-{train_ratio4bright}/train_embs.npy'
    if not os.path.exists(f'BRIGHT/bright/{embedding_model}-{train_ratio4bright}'):
        os.makedirs(f'BRIGHT/bright/{embedding_model}-{train_ratio4bright}')
    if not os.path.exists(f'BRIGHT/bright-{rewrite_llm}/{embedding_model}-{train_ratio4bright}'):
        os.makedirs(f'BRIGHT/bright-{rewrite_llm}/{embedding_model}-{train_ratio4bright}')

    if not os.path.isfile(original_path2) or not os.path.isfile(target_path2):
        original_embs = []
        rewrite_embs = []
        for task in tasks:
            examples = all_examples[task]
            examples_rewrite = all_examples_rewrite[task]
            queries = []
            rewrite_queries = []
            for (e, e_rewrite) in zip(examples, examples_rewrite):
                queries.append(e["query"])
                rewrite_queries.append(e_rewrite["rewrite_query"])

            cur_cache_file = os.path.join('cache', 'query_emb', embedding_model, task, f"long_False_{128}", f'query.npy')
            if os.path.isfile(cur_cache_file):
                query_embs = np.load(cur_cache_file)
            else:
                query_embs = []
                for i in tqdm(queries):
                    if len(i) > 4096:
                        i = i[:4096]
                    if embedding_model in ['bge-m3', 'bge-large-en-v1.5']:
                        query_embs.append(emb_model.encode(i))
                    else:
                        query_embs.append(emb_model.encode(i, prompt_name="query"))
                query_embs = np.array(query_embs)
                if not os.path.exists(os.path.join('cache', 'query_emb', embedding_model, task, f"long_False_{128}")):
                    os.makedirs(os.path.join('cache', 'query_emb', embedding_model, task, f"long_False_{128}"))
                np.save(cur_cache_file, query_embs)

            cur_cache_file = os.path.join('cache', 'rewrite_query_emb', embedding_model,rewrite_llm, task, f"long_False_{128}", f'query.npy')
            if os.path.isfile(cur_cache_file):
                rewrite_qeury_embs = np.load(cur_cache_file)
            else:
                rewrite_qeury_embs = []
                for i in tqdm(rewrite_queries):
                    if len(i) > 4096:
                        i = i[:4096]
                    if embedding_model in ['bge-m3', 'bge-large-en-v1.5']:
                        rewrite_qeury_embs.append(emb_model.encode(i))
                    else:
                        rewrite_qeury_embs.append(emb_model.encode(i, prompt_name="query"))
                rewrite_qeury_embs = np.array(rewrite_qeury_embs)
                if not os.path.exists(os.path.join('cache', 'rewrite_query_emb', embedding_model, rewrite_llm,  task, f"long_False_{128}")):
                    os.makedirs(os.path.join('cache', 'rewrite_query_emb', embedding_model, rewrite_llm, task, f"long_False_{128}"))
                np.save(cur_cache_file, rewrite_qeury_embs)
            original_embs.append(query_embs[len(examples) - int(len(examples)*train_ratio4bright):])
            rewrite_embs.append(rewrite_qeury_embs[len(examples) - int(len(examples)*train_ratio4bright):])
        original_embs = np.concatenate(original_embs, axis=0)
        rewrite_embs = np.concatenate(rewrite_embs, axis=0)
        np.save(original_path2, original_embs)
        np.save(target_path2 , rewrite_embs)


    train_ratio = 0.8
    valid_ratio = 0.1
    test_ratio = 0.1
    original_path = f'BRIGHT/stackexchange/{embedding_model}/all_embs.npy'
    target_path = f'BRIGHT/stackexchange-{rewrite_llm}/{embedding_model}/all_embs.npy'

    print(f"  Dataset - Original: {original_path}, Target: {target_path}")

    train_ds, valid_ds, test_ds = create_datasets(
            [original_path], [target_path], 
            train_ratio=train_ratio, 
            valid_ratio=valid_ratio, 
            test_ratio=test_ratio,
            random_state=42
        )
    print(f"  Dataset sizes - Train: {len(train_ds)}, Valid: {len(valid_ds)}, Test: {len(test_ds)}")
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, drop_last=False)
    valid_dl = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=4, drop_last=False)
    test_dl = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=4, drop_last=False)
    print(train_ds.dim)
    model = Model(input_dim=train_ds.dim, hidden_dim=[train_ds.dim * 2 for _ in range(layer_num)], layer_num=layer_num)

    save_path = os.path.join(save_dir, f"{embedding_model}_{rewrite_llm}.pt")
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    if not os.path.isfile(save_path):
        model, best_valid_loss = train_model(model, train_dl, valid_dl, device, epochs=epochs, lr=lr)
        train_ds, valid_ds, test_ds = create_datasets(
            [original_path2], [target_path2], 
            train_ratio=train_ratio, 
            valid_ratio=valid_ratio, 
            test_ratio=test_ratio,
            random_state=42
        )
        print(f"  Dataset sizes - Train: {len(train_ds)}, Valid: {len(valid_ds)}, Test: {len(test_ds)}")
        train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, drop_last=False)
        valid_dl = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=4, drop_last=False)
        test_dl = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=4, drop_last=False)
        model, best_valid_loss = train_model(model, train_dl, valid_dl, device, epochs=3, lr=lr / 50)
        torch.save(model.state_dict(), save_path)
        print(f"Model saved to {save_path}")
    else:
        model.load_state_dict(torch.load(save_path))
        model.to(device)
        print(f"Model loaded from {save_path}")
    


    all_task_results = []
    all_task_original_result = []
    for task in tasks:
        examples = all_examples[task]
        doc_pairs = all_doc_pairs[task]
        queries, query_ids = [], []
        doc_ids = []
        documents = []
        for dp in doc_pairs:
            doc_ids.append(dp['id'])
            documents.append(dp['content'])
        queries = []
        query_ids = []
        excluded_ids = {}
        gold_ids = []
        for e in examples:
            queries.append(e["query"])
            query_ids.append(e['id'])
            gold_ids.append(e['gold_ids'])
            excluded_ids[e['id']] = e['excluded_ids']
            overlap = set(e['excluded_ids']).intersection(set(e['gold_ids']))
            assert len(overlap)==0

        cur_cache_file = os.path.join('cache', 'doc_emb', embedding_model, task, f"long_False_{128}", f'0.npy')
        if os.path.isfile(cur_cache_file):
            doc_embs = np.load(cur_cache_file)
        else:
            doc_embs = []
            for i in tqdm(documents):
                doc_embs.append(emb_model.encode(i))
            doc_embs = np.array(doc_embs)
            if not os.path.exists(os.path.join('cache', 'doc_emb', embedding_model, task, f"long_False_{128}")):
                os.makedirs(os.path.join('cache', 'doc_emb', embedding_model, task, f"long_False_{128}"))
            np.save(cur_cache_file, doc_embs)

        cur_cache_file = os.path.join('cache', 'query_emb', embedding_model, task, f"long_False_{128}", f'query.npy')
        if os.path.isfile(cur_cache_file):
            query_embs = np.load(cur_cache_file)
        else:
            query_embs = []
            for i in tqdm(queries):
                if embedding_model in ['bge-m3', 'bge-large-en-v1.5']:
                    query_embs.append(emb_model.encode(i))
                else:
                    query_embs.append(emb_model.encode(i, prompt_name="query"))
            query_embs = np.array(query_embs)
            if not os.path.exists(os.path.join('cache', 'query_emb', embedding_model, task, f"long_False_{128}")):
                os.makedirs(os.path.join('cache', 'query_emb', embedding_model, task, f"long_False_{128}"))
            np.save(cur_cache_file, query_embs)

        
        query_embs = query_embs[:len(examples) - int(len(examples)*train_ratio4bright)]
        queries = queries[:len(examples) - int(len(examples)*train_ratio4bright)]
        query_ids = query_ids[:len(examples) - int(len(examples)*train_ratio4bright)]
        gold_ids = gold_ids[:len(examples) - int(len(examples)*train_ratio4bright)]
        final_emb = model(torch.from_numpy(query_embs).float().to(device))
        scores = final_emb.cpu().detach().numpy() @ doc_embs.T          
        scores = scores.tolist()
        emb_scores = {}
        for doc_score, query_id in zip(scores, query_ids):
            cur_scores = {}
            assert len(excluded_ids[query_id])==0 or (isinstance(excluded_ids[query_id][0], str) and isinstance(excluded_ids[query_id], list))
            for did,s in zip(doc_ids,doc_score):
                cur_scores[str(did)] = s
            for did in set(excluded_ids[str(query_id)]):
                if did!="N/A":
                    cur_scores.pop(did)
            cur_scores = sorted(cur_scores.items(),key=lambda x:x[1],reverse=True)[:1000]
            emb_scores[str(query_id)] = {}
            for pair in cur_scores:
                emb_scores[str(query_id)][pair[0]] = pair[1]
        ground_truth = {}
        for query_id, gold_id in zip(query_ids, gold_ids):
            ground_truth[query_id] = {}
            for gid in gold_id:
                ground_truth[query_id][gid] = 1
        result = calculate_retrieval_metrics(results=emb_scores, qrels=ground_truth)
        all_task_results.append(result)

        scores = query_embs @ doc_embs.T
        scores = scores.tolist()
        emb_scores = {}
        for doc_score, query_id in zip(scores, query_ids):
            cur_scores = {}
            assert len(excluded_ids[query_id])==0 or (isinstance(excluded_ids[query_id][0], str) and isinstance(excluded_ids[query_id], list))
            for did,s in zip(doc_ids,doc_score):
                cur_scores[str(did)] = s
            for did in set(excluded_ids[str(query_id)]):
                if did!="N/A":
                    cur_scores.pop(did)
            cur_scores = sorted(cur_scores.items(),key=lambda x:x[1],reverse=True)[:1000]
            emb_scores[str(query_id)] = {}
            for pair in cur_scores:
                emb_scores[str(query_id)][pair[0]] = pair[1]
        ground_truth = {}
        for query_id, gold_id in zip(query_ids, gold_ids):
            ground_truth[query_id] = {}
            for gid in gold_id:
                ground_truth[query_id][gid] = 1
        result = calculate_retrieval_metrics(results=emb_scores, qrels=ground_truth)
        all_task_original_result.append(result)

    for task, result, original_result in zip(tasks, all_task_results, all_task_original_result):
        print(f"{task}: {round(result['NDCG@10'] * 100,2)}, {round(original_result['NDCG@10'] * 100,2)}")
    print(f"Average NDCG@10: {round(np.mean([result['NDCG@10'] for result in all_task_results]) * 100,2)}, {round(np.mean([result['NDCG@10'] for result in all_task_original_result]) * 100,2)}")