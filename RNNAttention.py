import pandas as pd
import re
import matplotlib.pyplot as plt
import numpy as np


from sklearn.metrics import f1_score


import ast
import sys


import time


import torch
import torch.nn as nn
import torch.nn.functional as F

import math


train = pd.read_csv("/kaggle/input/test-train/train_6x6_mazes.csv")
train['input_sequence'] = train['input_sequence'].apply(ast.literal_eval)
train['output_path']   = train['output_path'].apply(ast.literal_eval)


def build_vocab(serie):
    vocab = np.concatenate((np.array(["pad", "start"], dtype=object), serie.explode().unique()))
    vocab_dict = dict()

    for id in range(vocab.shape[0]):
        vocab_dict[vocab[id]] = id
    return vocab, vocab_dict
    

vocab_input, vocab_input_dict = build_vocab(train['input_sequence'])
vocab_output, vocab_output_dict = build_vocab(train['output_path'])


del train


def newtrainn(train):
    newtrain = []
    k = 0
    rng = np.random.default_rng()
    
    for j in range(train.shape[0]):
        result = []
        flag =0
        result2 = []
        for i in train.iloc[j]["input_sequence"]:
            if flag == 1:
                result2.append(i)
            else:
                if i == '<ADJLIST_START>':
                    new = ""
                    continue
                if i == ';':
                    result.append(new)
                    new = ""
                    continue
                if i == '<ADJLIST_END>':
                    flag = 1
                    result2.append(i)
                    continue
                new += (i + " ")
        l = len(result)
        if len(result)>2:
            l = 2
        if len(result) == 0:
            continue
        for p in range(rng.integers(1, l+1)):
            perm = np.random.permutation(len(result))
            A = ['<ADJLIST_START>']
            for i in perm:
                A.extend(result[i].split() + [';'])
            A.extend(result2)
            newtrain.append({'input_sequence': A, 'output_path': train.iloc[j]['output_path'], 'maze_type':train.iloc[j]['maze_type']})
            
    
    return pd.DataFrame(newtrain)



from torch.utils.data import IterableDataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
class CSVBatches(IterableDataset):
    def __init__(self, path, feature_cols, target_col, batch_size, v_in, v_out, val = 0):
        self.path = path
        self.feature_cols = feature_cols
        self.target_col = target_col
        self.batch_size = batch_size
        self.vocab_in = v_in
        self.vocab_out = v_out
        self.count = 0
        self.val = val
        
    def __iter__(self):
        def numericalize(tokens, vocab):
            return [vocab["start"]] + [vocab[token] for token in tokens]
        
        chunk = pd.read_csv(self.path)
        chunk['input_sequence'] = chunk['input_sequence'].apply(ast.literal_eval)
        chunk['output_path'] = chunk['output_path'].apply(ast.literal_eval)
        if not self.val:
            new = newtrainn(chunk)
            chunk = pd.concat([chunk, new], ignore_index=True)
            del new
        X = chunk[self.feature_cols].apply(numericalize, vocab = self.vocab_in)
        y = chunk[self.target_col].apply(numericalize, vocab = self.vocab_out)

        del chunk
        
        rng1 = np.random.default_rng()
        perm = np.arange(X.shape[0])
        rng1.shuffle(perm)

        X = X.iloc[perm]
        y = y.iloc[perm]

        self.count = X.shape[0]
        if self.count % self.batch_size == 0:
            batches = self.count//self.batch_size
        else:
            batches = self.count//self.batch_size + 1
        for batch in range(batches):
            yield X[batch*self.batch_size : self.batch_size*(batch + 1)], y[batch*self.batch_size : self.batch_size*(batch + 1)]

def collate_fn(batch):
    Xc, Yc = batch
    src = [torch.tensor(item) for item in Xc]
    trg = [torch.tensor(item) for item in Yc]
    src_padded = pad_sequence(src, batch_first=True, padding_value=0)
    trg_padded = pad_sequence(trg, batch_first=True, padding_value=0)
    return src_padded, trg_padded


train_loader = DataLoader(CSVBatches("/kaggle/input/test-train/train_6x6_mazes.csv", "input_sequence", "output_path", 32, vocab_input_dict, vocab_output_dict), batch_size=None, collate_fn=collate_fn)
val_loader = DataLoader(CSVBatches("/kaggle/input/test-train/test_6x6_mazes.csv", "input_sequence", "output_path", 32, vocab_input_dict, vocab_output_dict,1), batch_size=None, collate_fn=collate_fn)
trainerr_loader = DataLoader(CSVBatches("/kaggle/input/test-train/train_6x6_mazes.csv", "input_sequence", "output_path", 32, vocab_input_dict, vocab_output_dict,1), batch_size=None, collate_fn=collate_fn)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Encoder(nn.Module):
    def __init__(self, input_vocab_size, emb_size, num_layers, hidd_dim, device, drop=0.4):
        super().__init__()
        self.embedding = nn.Embedding(input_vocab_size, emb_size)
        self.RNN = nn.RNN(emb_size, hidd_dim, num_layers, batch_first=True)
        self.num_layers = num_layers
        self.hidd_dim = hidd_dim
        self.device = device
        self.Drop = nn.Dropout(drop)
        self.to(device)
    def forward(self, batch):
        embed = self.Drop(self.embedding(batch))
        outputs, hidden =  self.RNN(embed)
        return outputs, hidden

class Attention(nn.Module):
    def __init__(self, hidd_dim, device):
        super().__init__()
        self.A = nn.Linear(hidd_dim*2, hidd_dim)
        self.activation = nn.Tanh()
        self.B = nn.Linear(hidd_dim, 1)
        self.to(device)
    def forward(self, H,S, src_mask = None):
        a = self.A(torch.cat([H, S[-1].unsqueeze(1).expand(-1,  H.shape[1], -1)], dim=2))
        a = self.activation(a)
        a = self.B(a)
        if src_mask is not None:
            a = a.masked_fill(src_mask.unsqueeze(-1), torch.finfo(a.dtype).min)
        a = F.softmax(a, dim=1)
        
        return torch.sum(a * H, dim=1)
        
class Decoder(nn.Module):
    def __init__(self, output_vocab, emb_size, num_layers, hidd_dim, device, drop=0.5):
        super().__init__()
        self.embedding = nn.Embedding(output_vocab, emb_size)
        self.RNN = nn.RNN(emb_size + hidd_dim , hidd_dim, num_layers, batch_first=True)
        self.output_layer = nn.Linear(hidd_dim*2 + emb_size, output_vocab)
        self.num_layers = num_layers
        self.hidd_dim = hidd_dim
        self.device = device
        self.Drop = nn.Dropout(drop)
        self.to(device)
        
    def forward(self, prev_batch, S, C):
        embed = self.Drop(self.embedding(prev_batch.unsqueeze(1)))
        if C.dim() == 2:
            C = C.unsqueeze(1) 
        outputs, S =  self.RNN(torch.cat([embed, C], dim=2), S)
        output = self.output_layer(torch.cat([embed.squeeze(1), C.squeeze(1), outputs.squeeze(1)], dim=1)) 
        return output, S
    


torch.manual_seed(42)
class Maze_train(nn.Module):
    def __init__(self, Encoder, Decoder, Attention, input_vocab_size, output_vocab, emb_size, num_layers, hidd_dim, device, max_len, extra, drop=0.35):
        super().__init__()
        self.Encoder = Encoder(input_vocab_size, emb_size, num_layers, hidd_dim, device,drop)
        self.Attention = Attention(hidd_dim, device)
        self.Decoder = Decoder(output_vocab, emb_size, num_layers, hidd_dim, device,drop)
        self.output_vocab = output_vocab
        self.Decvice = device
        self.max_len = max_len
        self.INOUT = extra
        self.to(device)
    def forward(self, Batch, output_batch, Teacher_forcing = 0.5):
        ans = torch.zeros(Batch.shape[0], output_batch.shape[1],  self.output_vocab).to(self.Decvice)
        outputs, S = self.Encoder(Batch)
        src_mask = (Batch == 0)
        C = self.Attention(outputs, S,src_mask)
        prev = output_batch[:,0]
        if output_batch.shape[1]> self.max_len:
            self.max_len = output_batch.shape[1] + 20
        for seq in range(1,output_batch.shape[1]):
            prev, S = self.Decoder(prev, S, C)
            ans[:,seq,:] = prev
            C = self.Attention(outputs, S, src_mask)
            prev = prev.argmax(1)
            teacher_force = torch.rand(1, device=self.Decvice).item() < Teacher_forcing
            prev = output_batch[:,seq] if teacher_force else prev
        return ans

    @torch.no_grad()
    def predict(self, Batch):
        outputs, S = self.Encoder(Batch)
        src_mask = (Batch == 0)
        C = self.Attention(outputs, S, src_mask)
        prev = torch.full((Batch.shape[0],), vocab_output_dict['start'], device = self.Decvice)
        preds = torch.full((Batch.shape[0], self.max_len), vocab_output_dict["<PATH_END>"], device = self.Decvice)
        preds[:, 0] = prev

        for t in range(1, self.max_len):
            prev, S = self.Decoder(prev, S, C)
            C = self.Attention(outputs, S, src_mask)
            prev = prev.argmax(1)
            preds[:, t] = prev
            if (prev == vocab_output_dict["<PATH_END>"]).all():
                break

        return preds
            

Model = Maze_train(Encoder, Decoder, Attention, vocab_input.shape[0], vocab_output.shape[0], 128, 2, 512, device,50, [vocab_input, vocab_input_dict, vocab_output, vocab_output_dict])

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, mean=0.0, std=0.1)
        m.weight.data[0].zero_()
    elif isinstance(m, nn.RNN):
        for name, param in m.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                nn.init.zeros_(param.data)

Model.apply(init_weights)



opt = torch.optim.Adam(Model.parameters(), lr=1e-4, weight_decay=1e-4)
crit = nn.CrossEntropyLoss(ignore_index=0, reduction='sum')
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=3)


def exact_match_accuracy(preds, targets):
    batch_size, max_len = preds.shape
    valid_mask = targets.ne(0) 
    em = preds.eq(targets) | ~valid_mask
    em = em.all(dim=1).float()
    return em.sum().item(), em.shape[0]




def train(model, dataloader, optimizer, criterion, clip):
    model.train()  
    epoch_loss = 0
    b = 1
    print("")
    for X,y in dataloader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        output = model(X, y)
        output_dim = output.shape[-1]

        output = output[:, 1:].reshape(-1, output_dim).to(device)
        y = y[:, 1:].reshape(-1)
        loss = criterion(output, y)
        loss.backward()  

        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        t = loss.item()
        
        sys.stdout.write("\r" )
        sys.stdout.flush()
        print("Current (Batch, batch_train_loss): " + f"({b}, {t})", end="", flush=True)
        epoch_loss += t
        b+=1
    print("")
    return epoch_loss / dataloader.dataset.count





def evaluate(model, dataloader, criterion, vs, eos_idx):
    model.eval()
    epoch_loss = 0
    total_token_count = 0
    em_correct = 0
    em_total = 0
    all_T = []
    all_p = []
    token_correct = 0
    token_total = 0
    
    with torch.no_grad():
        for src, trg in dataloader:
            src, trg = src.to(device), trg.to(device)
            output = model(src, trg, 0)
            
            pred = output.argmax(-1).to(device)
            
            a,b = exact_match_accuracy(pred[:, 1:], trg[:, 1:])
            em_correct += a
            em_total += b

            mask = (trg[:, 1:] != 0)
    
            all_T.extend(trg[:, 1:][mask].cpu().numpy().ravel())
            all_p.extend(pred[:, 1:][mask].cpu().numpy().ravel())
            
            
            
            temp = trg[:, 1:][mask].cpu().numpy().ravel() == pred[:, 1:][mask].cpu().numpy().ravel()
            token_correct += temp.sum()
            token_total += temp.shape[0]
            
            del pred

            
            output_dim = output.shape[-1]
            output = output[:, 1:].reshape(-1, output_dim).to(device)
            trg = trg[:, 1:].reshape(-1)
            loss = criterion(output, trg)
            epoch_loss += loss.item()
            total_token_count += (trg != 0).sum().item()
    
    model.train()
    return epoch_loss / total_token_count, em_correct/em_total, f1_score(all_T, all_p, average='micro', zero_division=0), token_correct/token_total
    


best_epoch = -1
best_valid_loss = float("inf")
save_path = "best_model.pt"
stopping_limit = 7
stopping = 0
res = []
for epoch in range(40):
    start_time = time.time()
    train_loss = train(Model, train_loader, opt, crit, 1)
    valid_loss, acc, f1score, token_acc = evaluate(Model, val_loader, crit, vocab_output.shape[0], vocab_output_dict['<PATH_END>'])
    scheduler.step(valid_loss)
    train_loss1, trainacc, trainf1score, token_train_acc = evaluate(Model, trainerr_loader, crit, vocab_output.shape[0], vocab_output_dict['<PATH_END>'])
    res.append([epoch+1, train_loss1, trainacc, trainf1score, token_train_acc, valid_loss, acc, f1score, token_acc])
        
    end_time = time.time()
    epoch_mins = int((end_time - start_time) / 60)
    epoch_secs = int(end_time - start_time - epoch_mins * 60)
    print(f"Epoch: {epoch+1:02} | Time: {epoch_mins}m {epoch_secs}s")
    print(f"\tTrain Loss: {train_loss1:.3f}")
    print(f"\t Val. Loss: {valid_loss:.3f}")
    print(f"The train accuracy: {trainacc}, and train F1 score: {trainf1score}")
    print(f"The accuracy: {acc}, and F1 score: {f1score}")
    print(f"The token train accuracy: {token_train_acc}, and token val accuracy: {token_acc}")

    if valid_loss < best_valid_loss:
        stopping = 0
        best_valid_loss = valid_loss
        best_epoch = epoch + 1
        torch.save(Model, "/kaggle/working/full_model.pt")
        torch.save(Model.state_dict(), '/kaggle/working/maze_model.pth')
    else:
        stopping += 1
        if stopping >= stopping_limit:
            break
    



import pickle

with open("vocab_all.pkl", "wb") as f:
    pickle.dump({
        "vocab_input": vocab_input,
        "vocab_input_dict": vocab_input_dict,
        "vocab_output": vocab_output,
        "vocab_output_dict": vocab_output_dict
    }, f, protocol=pickle.HIGHEST_PROTOCOL)


def parse_coords(s):
    nums = re.findall(r"-?\d+", s)
    return tuple(map(int, nums)) if len(nums) == 2 else None

def extract_between(tag, text):
    """Accepts many tag styles: <TAG_START>, <TAG START>, <TAG-START>, <TAGSTART>, etc."""
    patterns = [
        rf"<\s*{tag}\s*[_\-\s]?\s*START\s*>(.*?)<\s*{tag}\s*[_\-\s]?\s*END\s*>",
        rf"<\s*{tag}START\s*>(.*?)<\s*{tag}END\s*>",
        rf"<\s*{tag}\s*START\s*>(.*?)<\s*{tag}\s*END\s*>",
        rf"<\s*{tag.replace(' ', '_')}\s*START\s*>(.*?)<\s*{tag.replace(' ', '_')}\s*END\s*>",
    ]
    for p in patterns:
        m = re.search(p, text, re.S | re.I)
        if m:
            return m.group(1).strip()
    raise ValueError(f"Could not find section for tag '{tag}'. Tried multiple patterns.")

def plot_maze(tokens):
    text = " ".join(tokens)
    adj_section = extract_between("ADJLIST", text)
    origin_section = extract_between("ORIGIN", text)
    target_section = extract_between("TARGET", text)
    path_section = extract_between("PATH", text)

    origin = parse_coords(origin_section)
    target = parse_coords(target_section)

    # parse edges like "(r,c) <--> (r2,c2)"
    edge_matches = re.findall(r"\(\s*-?\d+\s*,\s*-?\d+\s*\)\s*<-->\s*\(\s*-?\d+\s*,\s*-?\d+\s*\)", adj_section)
    edges = []
    for em in edge_matches:
        coords = re.findall(r"\(\s*-?\d+\s*,\s*-?\d+\s*\)", em)
        a = parse_coords(coords[0])
        b = parse_coords(coords[1])
        edges.append((a, b))

    # parse path coordinates (supports parenthesized coords)
    path = [parse_coords(p) for p in re.findall(r"\(\s*-?\d+\s*,\s*-?\d+\s*\)", path_section)]
    if not path:
        # fallback: "r,c" tokens without parentheses
        nums = re.findall(r"-?\d+\s*,\s*-?\d+", path_section)
        path = [tuple(map(int, re.findall(r"-?\d+", s))) for s in nums]

    if not edges:
        raise ValueError("No edges found in adjacency list. Ensure format '(r,c) <--> (r2,c2)'.")

    # --------------------------
    # Grid size (cells indexed with (0,0) = top-left)
    # --------------------------
    all_nodes = {n for e in edges for n in e if n is not None}
    all_nodes.update([origin, target])
    all_nodes.update([p for p in path if p is not None])
    rows = 6
    cols = 6


    vertical_walls = np.ones((rows, cols + 1), dtype=bool)
    horizontal_walls = np.ones((rows + 1, cols), dtype=bool)

    for (r1, c1), (r2, c2) in edges:
        if r1 == r2:
            # same row, adjacent columns -> remove vertical wall between them
            c_between = min(c1, c2) + 1  # column index of the vertical segment between c and c+1
            vertical_walls[r1, c_between] = False
        elif c1 == c2:
            # same column, adjacent rows -> remove horizontal wall between them
            r_between = min(r1, r2) + 1  # row index of horizontal segment between r and r+1
            horizontal_walls[r_between, c1] = False
        else:
            # diagonal or invalid — ignore, but warn
            print(f"Warning: non-grid edge {(r1,c1)} <--> {(r2,c2)} ignored")


    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_aspect('equal')

    # Draw a full light-gray grid (every cell border)
    for r in range(rows):
        for c in range(cols):
            x0, x1 = c, c + 1
            y_top = rows - r
            y_bot = rows - r - 1
            ax.plot([x0, x1], [y_top, y_top], color='lightgray', lw=2)   # top
            ax.plot([x0, x1], [y_bot, y_bot], color='lightgray', lw=2)   # bottom
            ax.plot([x0, x0], [y_bot, y_top], color='lightgray', lw=2)   # left
            ax.plot([x1, x1], [y_bot, y_top], color='lightgray', lw=2)   # right

    # Draw vertical walls (black) using vertical_walls[r,c]
    for r in range(rows):
        for c in range(cols + 1):
            if vertical_walls[r, c]:
                x = c
                y_top = rows - r
                y_bot = rows - r - 1
                ax.plot([x, x], [y_bot, y_top], color='black', lw=5, solid_capstyle='butt')

    # Draw horizontal walls (black)
    for r in range(rows + 1):
        for c in range(cols):
            if horizontal_walls[r, c]:
                y = rows - r
                ax.plot([c, c + 1], [y, y], color='black', lw=5, solid_capstyle='butt')

    shade_path_cells = True
    if shade_path_cells and path:
        for (r, c) in path:
            # rectangle corners in plot coords
            x0, x1 = c, c + 1
            y_top = rows - r
            y_bot = rows - r - 1
            rect = plt.Rectangle((x0, y_bot), 1, 1, facecolor=(1, 0.9, 0.9), edgecolor=None, zorder=0)
            ax.add_patch(rect)

    # Plot path line and markers (convert (r,c) top-left -> matplotlib coords)
    if path:
        path_x = [c + 0.5 for (r, c) in path]
        path_y = [rows - r - 0.5 for (r, c) in path]
        ax.plot(path_x, path_y, linestyle='--', linewidth=2, color='red', zorder=4)
        ax.scatter(path_x[0], path_y[0], c='red', s=80, marker='o', zorder=5)  # start
        ax.scatter(path_x[-1], path_y[-1], c='red', s=80, marker='x', zorder=5)  # goal
    else:
        # if no path, still mark origin/target
        ox, oy = origin[1] + 0.5, rows - origin[0] - 0.5
        tx, ty = target[1] + 0.5, rows - target[0] - 0.5
        ax.scatter(ox, oy, c='red', s=80, marker='o', zorder=5)
        ax.scatter(tx, ty, c='red', s=80, marker='x', zorder=5)

    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_xticks(np.arange(cols))
    ax.set_yticks(np.arange(rows))
    plt.yticks([]) 
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    plt.tight_layout()
    plt.show()



vall = DataLoader(CSVBatches("/kaggle/input/val-train/val.csv", "input_sequence", "output_path", 5, vocab_input_dict, vocab_output_dict,1), batch_size=None, collate_fn=collate_fn)

def inverse_numericalise_inout(out, vocab, eos):
    A = []
    for i in range(out.shape[0]):
        temp = []
        for j in range(out.shape[1]):
            temp.append(vocab[out[i,j]])
            if out[i,j] == eos:
                break
        A.append(temp)
    return A


for X,y in vall:
    output = Model.predict(X)
    inX = inverse_numericalise_inout(X, vocab_input, vocab_input_dict['<PATH_START>'])
    predY = inverse_numericalise_inout(output, vocab_output, vocab_output_dict['<PATH_END>'])
    for i in range(X.shape[0]):
        plot_maze(inX[i] + predY[i])
        print("\n\n")
    break