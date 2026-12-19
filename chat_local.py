import json
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
device="cuda" if torch.cuda.is_available() else "cpu"
ckpt=torch.load(ROOT/"mpd_ai_model.pt",map_location=device,weights_only=False)
tok=json.load(open(ROOT/"tokenizer.json",encoding="utf-8"))
stoi=tok["stoi"]; itos={int(k):v for k,v in tok["itos"].items()}
vocab_size=ckpt["vocab_size"]; block_size=ckpt["block_size"]
n_embd=ckpt["n_embd"]; n_head=ckpt["n_head"]; n_layer=ckpt["n_layer"]
dropout=0.0

class Head(nn.Module):
    def __init__(self,hs):
        super().__init__(); self.key=nn.Linear(n_embd,hs,bias=False); self.query=nn.Linear(n_embd,hs,bias=False); self.value=nn.Linear(n_embd,hs,bias=False)
        self.register_buffer("tril",torch.tril(torch.ones(block_size,block_size)))
    def forward(self,x):
        B,T,C=x.shape; w=self.query(x)@self.key(x).transpose(-2,-1)*(self.key.out_features**-0.5)
        return F.softmax(w.masked_fill(self.tril[:T,:T]==0,float("-inf")),dim=-1)@self.value(x)
class MultiHead(nn.Module):
    def __init__(self):
        super().__init__(); self.heads=nn.ModuleList([Head(n_embd//n_head) for _ in range(n_head)]); self.proj=nn.Linear(n_embd,n_embd)
    def forward(self,x): return self.proj(torch.cat([h(x) for h in self.heads],dim=-1))
class FeedForward(nn.Module):
    def __init__(self): super().__init__(); self.net=nn.Sequential(nn.Linear(n_embd,4*n_embd),nn.ReLU(),nn.Linear(4*n_embd,n_embd))
    def forward(self,x): return self.net(x)
class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.attn=MultiHead(); self.ff=FeedForward(); self.ln1=nn.LayerNorm(n_embd); self.ln2=nn.LayerNorm(n_embd)
    def forward(self,x): return x+self.ff(self.ln2(x+self.attn(self.ln1(x))))
class MPDAI(nn.Module):
    def __init__(self):
        super().__init__(); self.token=nn.Embedding(vocab_size,n_embd); self.position=nn.Embedding(block_size,n_embd); self.blocks=nn.Sequential(*[Block() for _ in range(n_layer)]); self.ln=nn.LayerNorm(n_embd); self.head=nn.Linear(n_embd,vocab_size)
    def forward(self,idx):
        B,T=idx.shape; x=self.token(idx)+self.position(torch.arange(T,device=idx.device)); return self.head(self.ln(self.blocks(x)))
    @torch.no_grad()
    def generate(self,idx,max_new_tokens=220):
        for _ in range(max_new_tokens):
            logits=self(idx[:,-block_size:]); probs=F.softmax(logits[:,-1,:],dim=-1); idx=torch.cat([idx,torch.multinomial(probs,1)],dim=1)
        return idx

model=MPDAI().to(device); model.load_state_dict(ckpt["state_dict"]); model.eval()
print("MPD-AI is running. Type exit to quit.")
while True:
    q=input("\nYou: ").strip()
    if q.lower() in {"exit","quit"}: break
    prompt=f"User: {q}\nMPD-AI:"
    ids=[stoi[c] for c in prompt if c in stoi]
    x=torch.tensor([ids],dtype=torch.long,device=device)
    out=model.generate(x)[0].tolist()
    generated="".join(itos[i] for i in out)
    print("MPD-AI:",generated[len(prompt):].split("\n")[0].strip())
