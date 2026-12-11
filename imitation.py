import random
import numpy as np
import torch
from torch import nn
import gymnasium as gym
import minigrid
from minigrid.utils.baby_ai_bot import BabyAIBot

ENV = "BabyAI-GoToObj-v0"
# Fixed vocabulary for the simple GoToObj mission family.
WORDS = "go to the a red green blue purple yellow grey ball box key door".split()
VOCAB = {w:i+1 for i,w in enumerate(WORDS)}

def encode(obs):
    image = torch.tensor(obs["image"],dtype=torch.float32).flatten()/10
    words = torch.zeros(len(VOCAB)+1)
    for w in obs["mission"].lower().split():
        words[VOCAB.get(w,0)] = 1
    direction = torch.nn.functional.one_hot(torch.tensor(obs["direction"]),4).float()
    return torch.cat((image,words,direction))

def main():
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    torch.set_num_threads(2)
    env = gym.make(ENV)
    xs,ys=[],[]
    try:
        for seed in range(200):
            obs,_=env.reset(seed=seed)
            bot=BabyAIBot(env.unwrapped)
            done=False
            while not done:
                action=int(bot.replan())
                xs.append(encode(obs))
                ys.append(action)
                obs,_,terminated,truncated,_=env.step(action)
                done=terminated or truncated
        x,y=torch.stack(xs),torch.tensor(ys)
        model=nn.Sequential(nn.Linear(x.shape[1],128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,env.action_space.n))
        opt=torch.optim.Adam(model.parameters(),lr=.001)
        for epoch in range(30):
            for idx in torch.randperm(len(x)).split(64):
                loss=nn.functional.cross_entropy(model(x[idx]),y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            if (epoch+1)%5==0:
                print(f"epoch={epoch+1} train_loss={loss.item():.6f}")
        for policy in ("random","learned","zero_mission"):
            successes,total=0,0.
            env.action_space.seed(123)
            for seed in range(1000,1050):
                obs,_=env.reset(seed=seed)
                done=False
                ret=0.
                while not done:
                    if policy=="random":
                        action=env.action_space.sample()
                    else:
                        z=encode(obs)
                        if policy=="zero_mission":
                            z[147:147+len(VOCAB)+1]=0
                        with torch.no_grad():
                            action=int(model(z).argmax())
                    obs,r,terminated,truncated,_=env.step(action)
                    ret+=float(r)
                    done=terminated or truncated
                successes+=int(ret>0)
                total+=ret
            print(f"{policy}: success={successes}/50 mean_return={total/50:.6f}")
    finally:
        env.close()

if __name__=="__main__":
    main()
