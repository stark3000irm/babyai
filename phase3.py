import torch
from torch import nn
import gymnasium as gym
import minigrid
from minigrid.utils.baby_ai_bot import BabyAIBot
from imitation import encode, VOCAB

def main():
    torch.set_num_threads(2)
    env=gym.make("BabyAI-GoToLocal-v0")
    try:
        xs,ys=[],[]
        for seed in range(300):
            obs,_=env.reset(seed=seed)
            bot=BabyAIBot(env.unwrapped)
            done=False
            while not done:
                action=int(bot.replan())
                xs.append(encode(obs))
                ys.append(action)
                obs,_,term,trunc,_=env.step(action)
                done=term or trunc
        x,y=torch.stack(xs),torch.tensor(ys)
        start=147
        end=start+len(VOCAB)+1
        for seed in (42,43,44):
            for training in ("full","no_language"):
                torch.manual_seed(seed)
                model=nn.Sequential(nn.Linear(x.shape[1],128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,env.action_space.n))
                opt=torch.optim.Adam(model.parameters(),lr=.001)
                for epoch in range(30):
                    for idx in torch.randperm(len(x)).split(64):
                        z=x[idx].clone()
                        if training=="no_language": z[:,start:end]=0
                        loss=nn.functional.cross_entropy(model(z),y[idx])
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                for condition in ("correct","zero","shuffled"):
                    successes=0
                    returns=0.
                    for i in range(50):
                        other,_=env.reset(seed=2000+i)
                        wrong=encode(other)[start:end].clone()
                        obs,_=env.reset(seed=1000+i)
                        done=False
                        ret=0.
                        while not done:
                            z=encode(obs)
                            if training=="no_language" or condition=="zero": z[start:end]=0
                            elif condition=="shuffled": z[start:end]=wrong
                            with torch.no_grad(): action=int(model(z).argmax())
                            obs,r,term,trunc,_=env.step(action)
                            ret+=float(r)
                            done=term or trunc
                        successes+=int(ret>0)
                        returns+=ret
                    print(f"seed={seed} training={training} condition={condition} success={successes}/50 mean_return={returns/50:.6f}")
    finally:
        env.close()
if __name__=="__main__":
    main()
