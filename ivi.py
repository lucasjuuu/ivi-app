import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

st.title("IVI 🔒")
clave = st.text_input("Contraseña", type="password")
if clave != "ivi123":
    st.warning("Poné tu contraseña")
    st.stop()

paquete = torch.load('ivi_completo.pth', map_location='cpu')
stoi = paquete['stoi']; itos = paquete['itos']
vocab_size = paquete['vocab_size']; DIM=256
encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: ''.join([itos[i] for i in l])

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.weight=nn.Parameter(torch.ones(dim))
    def forward(self,x): return x / torch.sqrt(x.pow(2).mean(-1,keepdim=True)+1e-6) * self.weight
class Bloque(nn.Module):
    def __init__(self, dim, heads):
        super().__init__(); self.n=heads; self.d=dim//heads; self.qkv=nn.Linear(dim,3*dim,bias=False); self.proj=nn.Linear(dim,dim,bias=False); self.n1=RMSNorm(dim); self.n2=RMSNorm(dim); self.w1=nn.Linear(dim,dim*4,bias=False); self.w2=nn.Linear(dim,dim*4,bias=False); self.w3=nn.Linear(dim*4,dim,bias=False)
    def forward(self,x):
        h=self.n1(x); B,T,C=x.shape; qkv=self.qkv(h).view(B,T,3,self.n,self.d).permute(2,0,3,1,4); q,k,v=qkv[0],qkv[1],qkv[2]; att=(q@k.transpose(-2,-1))/math.sqrt(self.d); mask=torch.tril(torch.ones(T,T)).view(1,1,T,T); att=att.masked_fill(mask==0,float('-inf')); x=x+self.proj((F.softmax(att,-1)@v).transpose(1,2).contiguous().view(B,T,C)); h2=self.n2(x); return x+self.w3(F.silu(self.w1(h2))*self.w2(h2))
class IVI_LLM(nn.Module):
    def __init__(self, vs):
        super().__init__(); self.embed=nn.Embedding(vs,DIM); self.blocks=nn.ModuleList([Bloque(DIM,4) for _ in range(4)]); self.norm=RMSNorm(DIM); self.head=nn.Linear(DIM,vs,bias=False); self.head.weight=self.embed.weight
    def forward(self, idx):
        x=self.embed(idx)
        for b in self.blocks: x=b(x)
        return self.head(self.norm(x))
        
model=IVI_LLM(vocab_size); model.load_state_dict(paquete['pesos'], strict=False); model.eval()

def generar(inicio):
    idx=torch.tensor([encode(inicio)])
    with torch.no_grad():
        for _ in range(60):
            logits = model(idx[:,-64:])[:,-1,:] / 1.2
            p = F.softmax(logits, -1)
            if idx.shape[1] > 5:
                for t in idx[0,-5:].tolist():
                    p[0, t] = p[0, t] * 0.1
            nxt = torch.multinomial(p, 1)
            idx = torch.cat([idx, nxt], 1)
            texto = decode(idx[0].tolist())
            if texto.count(":") > 5 and len(texto) > len(inicio)+10:
                break
            if "\nVos:" in texto[len(inicio):]:
                break
    f = decode(idx[0].tolist())
    r = f.split("IVI:")[-1].split("Vos:")[0].strip() if "IVI:" in f else f[len(inicio):].strip()
    r_limpio = r.replace(":","").replace(".","").replace(" ","").strip()
    if len(r_limpio) < 3 or len(set(r)) < 3:
        return "Holaa! ¿Cómo andás? Contame algo, te escucho."
    return r[:200]
    
if "chat" not in st.session_state: st.session_state.chat=[]
msg=st.text_input("Escribile a IVI...")
if st.button("Enviar") and msg:
    st.session_state.chat.append(("Vos",msg)); st.session_state.chat.append(("IVI", generar(f"Vos: {msg}\nIVI:") or "Te entendí, contame más."))
for q,t in st.session_state.chat: st.write(f"**{q}:** {t}")
