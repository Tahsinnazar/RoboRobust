"""Read-only viewer for panda_rl.py checkpoints. Writes separate CSV reports."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import time
import cv2
import numpy as np

TITLE = "Panda | Lift evaluation"
BG, CARD, LINE = (23,18,14), (39,31,24), (68,57,47)
WHITE, DIM = (247,244,237), (193,177,158)
MINT, AMBER, BLUE = (172,224,88), (106,185,255), (247,179,111)


def panel(frame, trained, n, count, limit, scores, heights, result, distance,
          grasp, held, paused, speed, summary=False):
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
    label(1176,44,f"SAC     /     {trained:,} training steps     /     Evaluation",.55,DIM,right=True)
    img[76:616,24:744] = cv2.resize(frame,(720,540))
    active = len(scores)
    won = sum(r[0] for r in result)
    finished = len(result) == n
    color = MINT if finished and result[-1][0] else AMBER if finished else BLUE
    stage = ("Lift confirmed" if result[-1][0] else "Time limit") if finished else (
        "Holding above target" if held else "Grasp detected" if grasp else "No grasp")
    box(24,76,720,42,CARD)
    label(40,104,f"Trial {n:02d} / {count:02d}     |     Step {active} / {limit}",.55)
    label(727,104,"COMPLETE" if summary else "PAUSED" if paused else stage,.55,color,1,True)
    box(24,612,int(720*active/limit),4,color)
    box(764,76,412,540,CARD)
    label(786,109,"TRIAL SCORE",.47,DIM)
    label(786,161,f"{scores[-1]:.2f}",1.24,WHITE,2)
    label(1152,109,"SUCCESS RATE",.47,DIM,right=True)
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
    label(42,661,"CUBE HEIGHT   /   CURRENT TRIAL",.47,DIM)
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
    label(24,783,"SPACE  Pause     A / D  Orbit     W / S  Zoom     F  Speed     Q  Exit",.51,DIM)
    label(1176,783,f"{speed:g}x",.55,MINT,2,True)
    return img


def play(total):
    import panda_rl as rl
    checkpoint=rl.ROOT/"policy.zip"
    if not checkpoint.is_file():
        raise SystemExit("No panda_runs/policy.zip yet. Wait for the first saved checkpoint.")
    model=rl.SAC.load(checkpoint,device="cpu")
    env=rl.Lift(42)
    report=rl.ROOT/("evaluation_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".csv")
    print(f"Checkpoint: {model.num_timesteps:,} steps. Results: {report}",flush=True)
    renderer=None
    results=[]
    speed=1.
    paused=False
    try:
        with report.open("x",newline="",encoding="utf-8") as f:
            writer=csv.writer(f)
            writer.writerow(["training_steps","trial","seed","success","score","steps","peak_cm","grasp_steps","max_hold_steps","closest_cm"])
            for n in range(1,total+1):
                obs,_=env.reset(seed=9999+n)
                if renderer is None:
                    renderer,cam,frame=rl.frame_renderer(env)
                    cv2.namedWindow(TITLE,cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(TITLE,1100,737)
                scores=[]
                heights=[]
                grasp_steps=best=0
                closest=float("inf")
                done=False
                while True:
                    start=time.perf_counter()
                    if not paused and not done:
                        action,_=model.predict(obs,deterministic=True)
                        obs,reward,win,timeout,info=env.step(action)
                        scores.append((scores[-1] if scores else 0)+reward)
                        heights.append(info["height"]*100)
                        dist=float(np.linalg.norm(env.delta))*100
                        closest=min(closest,dist)
                        grasp_steps+=int(info["grasp"])
                        best=max(best,env.held)
                        done=win or timeout
                        if done:
                            results.append((bool(win),scores[-1]))
                            writer.writerow([model.num_timesteps,n,9999+n,int(win),round(scores[-1],3),
                                             env.t,round(max(0,max(heights)),2),grasp_steps,best,round(closest,2)])
                            f.flush()
                            print(f"Trial {n}: {'lift' if win else 'miss'} | score {scores[-1]:.2f}",flush=True)
                            end=time.perf_counter()+1.2
                    summary=done and n==total
                    view=panel(cv2.cvtColor(frame(),cv2.COLOR_RGB2BGR),model.num_timesteps,n,total,
                               rl.HORIZON,scores,heights,results,dist,info["grasp"],env.held,paused,speed,summary)
                    cv2.imshow(TITLE,view)
                    wait=45 if paused or done else max(1,int(50/speed-1000*(time.perf_counter()-start)))
                    k=cv2.waitKey(wait)&255
                    if k in (27,113) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)<1:
                        return
                    if k==32 and not summary:
                        paused=not paused
                    if k==102:
                        speed={1.:2.,2.:.5,.5:1.}[speed]
                    cam.azimuth+=6*((k==100)-(k==97))
                    cam.distance=float(np.clip(cam.distance+.12*((k==115)-(k==119)),.4,5))
                    if done and not summary and not paused and time.perf_counter()>=end:
                        break
    finally:
        if renderer is not None:
            renderer.close()
        cv2.destroyAllWindows()
        env.close()
        print(f"Successful lifts: {sum(r[0] for r in results)}/{len(results)}. CSV: {report}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes",default=10,type=int)
    args=parser.parse_args()
    if args.episodes<1:
        parser.error("Choose at least one episode.")
    play(args.episodes)
