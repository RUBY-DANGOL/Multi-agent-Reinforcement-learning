"""Interactive physics display. No checkpoint required."""
import math
import pygame as pg
from balance import Team, HEIGHT, GAP, DT

def main():
    pg.init()
    win = pg.display.set_mode((1080,690))
    pg.display.set_caption("Rescue robotics  /  Live balance")
    clock = pg.time.Clock()
    title = pg.font.SysFont("segoeui",28,bold=True)
    font = pg.font.SysFont("segoeui",18)
    blue,green,white = "#50baff","#50e3ac","#e1ecfa"
    team = Team()
    paused = manual = False
    tick = 0
    def label(x,y,msg,color=white,face=font):
        win.blit(face.render(msg,True,color),(x,y))
    while True:
        for event in pg.event.get():
            if event.type==pg.QUIT or event.type==pg.KEYDOWN and event.key==pg.K_ESCAPE:
                pg.quit()
                return
            if event.type!=pg.KEYDOWN:
                continue
            if event.key==pg.K_SPACE:
                paused = not paused
            if event.key==pg.K_r:
                team,tick,manual = Team(),0,False
            if event.key==pg.K_w:
                manual = not manual
            if event.key==pg.K_d:
                team.air.apply_impulse_at_local_point((-.95,0))
            if event.key==pg.K_k:
                team.dog.apply_impulse_at_local_point((0,.7),(.25,0))
        if not paused:
            for _ in range(4):
                team.step(manual or 2<=tick*DT<10)
                tick += 1
        dog,air = team.dog,team.air
        def pt(p):
            return round(585+325*(p[0]-dog.position.x)),round(572-325*p[1])
        win.fill("#0b1726")
        for i in range(math.floor(dog.position.x*2)-4,math.floor(dog.position.x*2)+4):
            x,y = pt((i/2,0))
            pg.draw.line(win,"#1b3044",(x,115),(x,y))
            label(x+5,y+4,f"{i/2:g} m","#8da9c2")
        pg.draw.line(win,"#829bb3",(0,572),(1080,572),3)
        x,y = pt((dog.position.x-GAP,HEIGHT))
        pg.draw.circle(win,"#476483",(x,y),20,2)
        pg.draw.line(win,"#476483",(x,y),pt(air.position),2)
        for i,pair in enumerate(team.legs):
            color = "#277967" if i<2 else green
            for motor in pair:
                leg = motor.b
                a,b = [pt(leg.local_to_world((0,h))) for h in [.1,-.1]]
                pg.draw.line(win,color,a,b,12)
                pg.draw.circle(win,color,b,9)
                pg.draw.circle(win,"#102335",b,4)
        for body,w,h,color in [(dog,.315,.07,green),(air,.16,.04,blue)]:
            pg.draw.polygon(win,color,[pt(body.local_to_world((i*w,j*h))) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]])
        for sign in [-1,1]:
            def wing(x,y):
                return pt(air.local_to_world((sign*x,y)))
            pg.draw.line(win,blue,wing(.1,0),wing(.2,.05),7)
            pg.draw.line(win,white,wing(.125,.05),wing(.275,.05),4)
        pg.draw.circle(win,"#092739",pt(dog.local_to_world((.26,.02))),6)
        state = "PAUSED" if paused else "REGROUP" if team.wait else "WALK" if team.speed>.01 else "BALANCE"
        label(30,18,"FIELD LAB    /    Live joint physics",white,title)
        label(830,18,f"{state}   {tick*DT:.1f}s","#ffbd63" if team.wait else green,title)
        label(30,65,f"Drone altitude  {air.position.y:.2f} m     Pitch  {math.degrees(air.angle):+.1f}°",blue)
        label(430,65,f"Dog pitch  {math.degrees(dog.angle):+.1f}°     Gap  {dog.position.x-air.position.x:.2f} m",green)
        label(30,626,"SPACE   Pause / resume      R   Reset      W   "+("End continuous walk" if manual else "Continuous walk")+"      D   Push drone      K   Nudge dog      ESC   Exit")
        pg.display.flip()
        clock.tick(60)

if __name__=="__main__":
    main()
