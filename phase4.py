import torch
from torch import nn
import gymnasium as gym
import minigrid
from minigrid.utils.baby_ai_bot import BabyAIBot
from imitation import encode,VOCAB

class Policy(nn.Module):
    def __init__(self,actions):
        super().__init__()
        self.visual=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,32,3,padding=1),nn.ReLU(),nn.Flatten(),nn.Linear(32*49,64),nn.ReLU())
        self.rnn=nn.GRU(64+len(VOCAB)+1+4,128,batch_first=True)
        self.head=nn.Linear(128,actions)
    def forward(self,x,h=None):
        b,t,d=x.shape
        v=self.visual(x[...,:147].reshape(b*t,7,7,3).permute(0,3,1,2)).reshape(b,t,64)
        z,h=self.rnn(torch.cat((v,x[...,147:]),-1),h)
        return self.head(z),h

def main():
    torch.set_num_threads(2)
    env=gym.make("BabyAI-GoToLocal-v0")
    try:
        demos=[]
        for seed in range(1000):
            obs,_=env.reset(seed=seed)
            bot=BabyAIBot(env.unwrapped)
            xs,ys=[],[]
            done=False
            while not done:
                action=int(bot.replan())
                xs.append(encode(obs));ys.append(action)
                obs,_,term,trunc,_=env.step(action)
                done=term or trunc
            demos.append((torch.stack(xs),torch.tensor(ys)))
        end=147+len(VOCAB)+1
        for seed in (42,43,44):
            for mode in ("full","no_language"):
                torch.manual_seed(seed)
                model=Policy(env.action_space.n)
                opt=torch.optim.Adam(model.parameters(),lr=.001)
                for epoch in range(20):
                    for ids in torch.randperm(len(demos)).split(32):
                        xx=[demos[i][0] for i in ids]
                        yy=[demos[i][1] for i in ids]
                        x=nn.utils.rnn.pad_sequence(xx,batch_first=True)
                        y=nn.utils.rnn.pad_sequence(yy,batch_first=True,padding_value=-100)
                        if mode=="no_language": x[...,147:end]=0
                        logits,_=model(x)
                        loss=nn.functional.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100)
                        opt.zero_grad();loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(),1.)
                        opt.step()
                for condition in ("correct","zero","shuffled"):
                    wins,total=0,0.
                    for i in range(50):
                        other,_=env.reset(seed=3000+i)
                        wrong=encode(other)[147:end]
                        obs,_=env.reset(seed=2000+i)
                        h=None;done=False;ret=0.
                        while not done:
                            z=encode(obs)
                            if mode=="no_language" or condition=="zero": z[147:end]=0
                            elif condition=="shuffled": z[147:end]=wrong
                            with torch.no_grad():
                                logits,h=model(z[None,None,:],h)
                                action=int(logits.argmax(-1).item())
                            obs,r,term,trunc,_=env.step(action)
                            ret+=float(r);done=term or trunc
                        wins+=int(ret>0);total+=ret
                    print(f"seed={seed} model={mode} condition={condition} success={wins}/50 mean_return={total/50:.6f}",flush=True)
    finally:
        env.close()
if __name__=="__main__":
    main()
