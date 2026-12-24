"""Live SAC training. --steps specifies the total target including resumed steps."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import time
import panda_rl as rl
import cv2
import numpy as np

TITLE = "Panda | Live SAC training"
BG, CARD, LINE = (23,18,14), (39,31,24), (68,57,47)
WHITE, DIM = (247,244,237), (193,177,158)
MINT, AMBER, BLUE = (172,224,88), (106,185,255), (247,179,111)


def panel(frame, trained, n, count, limit, scores, heights, result, distance,
          grasp, held, paused, speed, phase):
    img = np.full((804,1200,3), BG, np.uint8)

    def box(x,y,w,h,color):
        img[y:y+h,x:x+w] = color

    def label(x,y,value,size=.54,color=WHITE,bold=1,right=False):
        font = cv2.FONT_HERSHEY_SIMPLEX
        if right:
            x -= cv2.getTextSize(value,font,size,bold)[0][0]
        cv2.putText(img,value,(x,y),font,size,color,bold,cv2.LINE_AA)

    box(24,22,6,30,MINT)
    label(44,46,"PANDA    /    CUBE LIFT",.75,WHITE,2)
    label(1176,44,f"LIVE     /     {phase}     /     {trained:,} of {count:,} steps",.55,DIM,right=True)
    img[76:616,24:744] = cv2.resize(frame,(720,540))
    active = len(scores)
    won = sum(r[0] for r in result)
    finished = len(result) == n
    color = MINT if finished and result[-1][0] else AMBER if finished else BLUE
    stage = ("Lift confirmed" if result[-1][0] else "Time limit") if finished else (
        "Holding above target" if held else "Grasp detected" if grasp else "No grasp")
    box(24,76,720,42,CARD)
    label(40,104,f"Episode {n:02d}     |     Step {active} / {limit}",.55)
    label(727,104,"PAUSED" if paused else stage,.55,color,1,True)
    box(24,612,int(720*active/limit),4,color)
    box(764,76,412,540,CARD)
    label(786,109,"TRIAL SCORE",.47,DIM)
    label(786,161,f"{scores[-1]:.2f}",1.24,WHITE,2)
    label(1152,109,"SESSION WINS",.47,DIM,right=True)
    label(1152,161,f"{won/len(result):.0%}" if result else "--",1.18,MINT,2,True)
    label(786,191,"Total reward",.47,DIM)
    label(1152,191,f"{won} of {len(result)} completed",.47,DIM,right=True)
    box(786,213,366,1,LINE)
    label(786,245,"LIFT HEIGHT",.47,DIM)
    label(1152,245,f"{heights[-1]:.1f} cm  /  5 cm",.64,WHITE,1,True)
    box(786,262,366,8,LINE)
    box(786,262,int(366*np.clip(heights[-1]/5,0,1)),8,MINT)
    for i,(key,value) in enumerate([
        ("Peak lift",f"{max(0,max(heights)):.1f} cm"),
        ("Gripper to cube",f"{distance:.1f} cm"),
        ("Finger contact","Both pads" if grasp else "No full grip"),
        ("Consecutive holds",f"{held} / 5 steps")]):
        y=308+37*i
        label(786,y,key,.53,DIM)
        label(1152,y,value,.54,MINT if i>=2 and grasp else WHITE,1,True)
    box(786,440,366,1,LINE)
    label(786,474,"SUCCESS RULE",.47,DIM)
    label(786,506,"Grip the cube and lift it 5 cm.",.55)
    label(786,534,"Hold for 5 steps to earn +100.",.55)
    label(786,585,"Mean completed score",.5,DIM)
    label(1152,585,f"{np.mean([r[1] for r in result]):.2f}" if result else "--",.57,WHITE,1,True)
    box(24,632,720,118,CARD)
    label(42,661,"CUBE HEIGHT   /   CURRENT EPISODE",.47,DIM)
    top=max(7,max(heights))
    def yval(h):
        return 735-int(60*np.clip(h/top,0,1))
    y=yval(5)
    for x in range(44,665,12):
        box(x,y,6,1,DIM)
    label(726,y+5,"5 cm",.43,DIM,right=True)
    pts=np.array([(44+int(i*617/max(1,limit-1)),yval(h)) for i,h in enumerate(heights)],np.int32)
    cv2.polylines(img,[pts],False,BLUE,2,cv2.LINE_AA)
    cv2.circle(img,tuple(pts[-1]),4,BLUE,-1)
    box(764,632,412,118,CARD)
    label(786,661,"LAST 10 TRIALS",.47,DIM)
    label(1152,661,"Lift   /   Miss",.46,DIM,right=True)
    for i,r in enumerate(result[-10:]):
        x=786+37*i
        box(x,680,32,28,MINT if r[0] else AMBER)
        label(x+9,701,"L" if r[0] else "M",.53,BG,2)
    label(786,734,"L = lift     M = miss",.45,DIM)
    label(24,783,"SPACE  Pause     A / D  Orbit     W / S  Zoom     F  Speed     Q  Save + exit",.51,DIM)
    label(1176,783,"FAST" if speed==0 else f"{speed:g}x",.55,MINT,2,True)
    return img


class StopLive(Exception):
    pass


class LiveLift(rl.Lift):
    def __init__(self, target, writer, log):
        super().__init__(42)
        self.target, self.writer, self.log = target, writer, log
        self.speed = 1
        self.results = []
        self.renderer = None
        self.stop = False
        self.paused = False

    def reset(self, **kw):
        state, info = super().reset(**kw)
        self.heights, self.scores = [], []
        if self.renderer is None:
            self.renderer, self.cam, self.frame = rl.frame_renderer(self)
            cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(TITLE,1100,737)
        return state, info

    def step(self, action):
        start = time.perf_counter()
        obs, reward, win, timeout, info = super().step(action)
        self.total += 1
        episode = len(self.results)+1
        self.scores.append((self.scores[-1] if self.scores else 0.)+reward)
        self.heights.append(info['height']*100)
        if win or timeout:
            self.results.append((win,self.scores[-1]))
            self.writer.writerow([self.total,episode,int(win),self.t,round(self.scores[-1],3),
                                  round(max(0,max(self.heights)),2)])
            self.log.flush()
        # Draw before SB3 resets a completed episode, preserving the final pose.
        if self.speed or self.total%10==0 or self.t==1 or win or timeout or self.total==self.target:
            while True:
                phase = "Random exploration" if self.total<=self.warmup else "SAC learning"
                view=panel(cv2.cvtColor(self.frame(),cv2.COLOR_RGB2BGR),self.total,episode,
                           self.target,rl.HORIZON,self.scores,self.heights,self.results,
                           float(np.linalg.norm(self.delta))*100,info['grasp'],self.held,
                           self.paused,self.speed,phase)
                cv2.imshow(TITLE,view)
                delay=1 if not self.speed else max(1,int(50/self.speed-1000*(time.perf_counter()-start)))
                k=cv2.waitKey(40 if self.paused else delay)&255
                if k in (27,113) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)<1:
                    self.stop=True
                    break
                if k==32:
                    self.paused=not self.paused
                if k==102:
                    self.speed={1:2,2:0,0:0.5,0.5:1}[self.speed]
                self.cam.azimuth+=6*((k==100)-(k==97))
                self.cam.distance=float(np.clip(self.cam.distance+.12*((k==115)-(k==119)),.4,5))
                if not self.paused:
                    break
        return obs,reward,win,timeout,info

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
        cv2.destroyAllWindows()
        super().close()


class LiveProgress(rl.BaseCallback):
    def _on_step(self):
        return True

    def _on_rollout_end(self):
        # The completed transition has now entered the replay buffer.
        if self.training_env.envs[0].unwrapped.stop:
            raise StopLive()
        if self.num_timesteps%1000==0:
            print(f"{self.num_timesteps:,} steps",flush=True)
        if self.num_timesteps%10000==0:
            rl.save(self.model,rl.ROOT)


def run(target):
    rl.ROOT.mkdir(parents=True,exist_ok=True)
    policy,memory=rl.ROOT/"policy.zip",rl.ROOT/"memory.pkl"
    if policy.exists()!=memory.exists():
        raise SystemExit("Incomplete checkpoint. Keep both policy.zip and memory.pkl together.")
    report=rl.ROOT/("live_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".csv")
    with report.open("x",newline="",encoding="utf-8") as log:
        writer=csv.writer(log)
        writer.writerow(["training_step","session_episode","success","steps","reward","peak_cm"])
        env=LiveLift(target,writer,log)
        try:
            if policy.exists():
                model=rl.SAC.load(policy,env=env,device="cpu")
                model.load_replay_buffer(memory)
                model.get_env().seed(42+model.num_timesteps)
            else:
                model=rl.new_model(env)
            env.total=model.num_timesteps
            env.warmup=model.learning_starts
            if target<=env.total:
                print(f"Already at {env.total:,} steps. Use a larger --steps target to continue.")
                return
            print(f"Live training from {env.total:,} to {target:,}. Q saves and exits.",flush=True)
            try:
                model.learn(target-env.total,callback=LiveProgress(),reset_num_timesteps=False)
            except (StopLive, KeyboardInterrupt):
                print("Stopping and saving...")
            rl.save(model,rl.ROOT)
        finally:
            env.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps",type=int,default=100000)
    run(parser.parse_args().steps)
