import json, os, math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import requests

torch.set_num_threads(4)
torch.manual_seed(42)
root=Path("neural-chat")
facts=[
("почему небо голубое","Небо голубое из-за рассеяния солнечного света молекулами воздуха. Короткие волны рассеиваются сильнее длинных."),
("что такое нейросеть","Нейросеть состоит из вычислительных слоев. Каждый слой преобразует числа с помощью весов и нелинейных функций."),
("что такое солнце","Солнце это звезда в центре Солнечной системы. В его ядре водород превращается в гелий."),
("что такое вода","Вода состоит из молекул H2O. Она бывает жидкой, твердой и газообразной."),
("что такое компьютер","Компьютер обрабатывает данные и выполняет программы. Процессор выполняет инструкции."),
("что такое математика","Математика изучает числа, формы, структуры и закономерности."),
("привет","Привет! Чем я могу помочь?"),
("как дела","Все хорошо. Готов отвечать на вопросы."),
("кто ты","Я маленькая языковая нейросеть, обученная с нуля для эксперимента."),
("что такое земля","Земля это планета, на которой мы живем. Она вращается вокруг Солнца."),
("почему идет дождь","Водяной пар охлаждается и превращается в капли. Когда капли становятся достаточно большими, они падают."),
("что такое свет","Свет это электромагнитное излучение, которое может воспринимать глаз."),
("что такое число","Число помогает считать предметы и измерять величины."),
("что такое язык","Язык помогает людям выражать мысли и общаться."),
("как учится нейросеть","При обучении сеть делает предсказание, измеряет ошибку и изменяет веса."),
("что такое энергия","Энергия описывает способность системы совершать работу и изменяться.")
]
import random
rng=random.Random(42)
lines=[]
for q,a in facts:
    for pre in ["", "Расскажи: ", "Объясни: "]:
        lines.append("Пользователь: "+pre+q+"?\nСеть: "+a+"\n")
    lines.append("Пользователь: "+q.capitalize()+"\nСеть: "+a+"\n")
rng.shuffle(lines)
corpus="".join(lines)
chars=sorted(set(corpus))
stoi={c:i for i,c in enumerate(chars)}
itos={i:c for c,i in stoi.items()}
class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.l1=nn.LayerNorm(d)
        self.att=nn.MultiheadAttention(d,4,batch_first=True)
        self.l2=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
    def forward(self,x,mask):
        z=self.l1(x)
        x=x+self.att(z,z,z,attn_mask=mask,need_weights=False)[0]
        return x+self.ff(self.l2(x))
class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(len(chars),64)
        self.pos=nn.Embedding(96,64)
        self.blocks=nn.ModuleList([Block(64) for _ in range(2)])
        self.norm=nn.LayerNorm(64)
        self.head=nn.Linear(64,len(chars),bias=False)
    def forward(self,t):
        n=t.shape[1]
        x=self.emb(t)+self.pos(torch.arange(n))
        mask=torch.triu(torch.ones(n,n,dtype=torch.bool),1)
        for b in self.blocks: x=b(x,mask)
        return self.head(self.norm(x))
net=GPT()
checkpoint=root/"model.pt"
if checkpoint.exists():
    net.load_state_dict(torch.load(checkpoint,weights_only=True))
else:
    data=torch.tensor([stoi[c] for c in corpus])
    opt=torch.optim.AdamW(net.parameters(),lr=0.002)
    for step in range(600):
        starts=torch.randint(len(data)-97,(16,))
        batch=torch.stack([data[i:i+97] for i in starts])
        logits=net(batch[:,:96])
        loss=F.cross_entropy(logits.reshape(-1,len(chars)),batch[:,1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
        opt.step()
        if step%100==0: print(step,loss.item(),flush=True)
    torch.save(net.state_dict(),checkpoint)
net.eval()
event=json.load(open(os.environ["GITHUB_EVENT_PATH"],encoding="utf-8"))
issue=event["issue"]
url=f'https://api.github.com/repos/{os.environ["GITHUB_REPOSITORY"]}/issues/{issue["number"]}/comments'
headers={"Authorization":"Bearer "+os.environ["GH_TOKEN"],"Accept":"application/vnd.github+json"}
r=requests.get(url,headers=headers,timeout=30);r.raise_for_status()
turns=["Пользователь: "+(issue.get("body") or "Привет")[:500]]
if event.get("comment"):
    owner=os.environ["GITHUB_REPOSITORY"].split("/")[0]
    target=event["comment"]["id"]
    for comment in r.json():
        body=comment.get("body") or ""
        if comment["id"] > target: break
        if body.startswith("**Neural Chat**"):
            turns.append("Сеть: "+body.split("\n",1)[-1].strip()[:500])
        elif comment["user"]["login"] == owner:
            turns.append("Пользователь: "+body[:500])
prompt="\n".join(turns[-5:])+"\nСеть: "
ids=[stoi.get(c,stoi.get(" ",0)) for c in prompt]
with torch.inference_mode():
    for _ in range(180):
        logits=net(torch.tensor([ids[-96:]]))[0,-1]/0.75
        vals,idx=torch.topk(logits,8)
        nxt=idx[torch.multinomial(torch.softmax(vals,dim=0),1)].item()
        ids.append(nxt)
        if itos[nxt]=="\n": break
answer="".join(itos[i] for i in ids[-(len(ids)-len(prompt)):]) if len(ids)>len(prompt) else ""
r=requests.post(url,headers=headers,json={"body":"**Neural Chat**\n\n"+answer.strip()},timeout=30);r.raise_for_status()
