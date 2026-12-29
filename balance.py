"""Sagittal-plane quadruped and twin-thrust UAV, SI units."""
import argparse
import json
import math
from pathlib import Path
import pymunk as pm

DT = 1/240
LINK = .20
GAP = .55
HEIGHT = 1.45

def clamp(x, limit):
    return max(-limit,min(limit,x))

def angles(x,y):
    bend = math.acos(min(1,math.hypot(x,y)/(2*LINK)))
    return math.atan2(x,y)+bend,-2*bend

class Team:
    def __init__(self):
        self.space = pm.Space()
        self.space.gravity = (0,-9.81)
        self.space.iterations = 100
        self.space.collision_slop = .001
        floor = pm.Segment(self.space.static_body,(-20,0),(100,0),0)
        floor.friction = 1
        self.space.add(floor)
        self.dog = self.body(8,.63,.14,(0,.44))
        self.air = self.body(1.2,.46,.08,(-GAP,HEIGHT))
        self.legs = []
        for i,h in enumerate([-.24,.24,-.24,.24]):
            parent = self.dog
            joint = (h,-.06)
            motors = []
            a,b = angles(0,.356)
            for angle in [a,a+b]:
                leg = pm.Body(.4,.4*LINK**2/12)
                leg.angle = angle
                leg.position = parent.local_to_world(joint)-leg.local_to_world((0,LINK/2))
                shape = pm.Segment(leg,(0,LINK/2),(0,-LINK/2),.024)
                shape.friction = 1.2
                shape.filter = pm.ShapeFilter(group=1)
                pin = pm.PivotJoint(parent,leg,joint,(0,LINK/2))
                motor = pm.SimpleMotor(parent,leg,0)
                motor.max_force = 18
                self.space.add(leg,shape,pin,motor)
                motors.append(motor)
                parent,joint = leg,(0,-LINK/2)
            self.legs.append(motors)
        self.phase = self.speed = 0
        self.wait = False

    def body(self,mass,w,h,p):
        body = pm.Body(mass,pm.moment_for_box(mass,(w,h)))
        body.position = p
        shape = pm.Poly.create_box(body,(w,h))
        shape.filter = pm.ShapeFilter(group=1)
        self.space.add(body,shape)
        return body

    def step(self,walk):
        dog,air = self.dog,self.air
        dx = dog.position.x-GAP-air.position.x
        dy = HEIGHT-air.position.y
        error = max(abs(dx),abs(dy),abs(dog.angle),abs(air.angle),abs(dog.position.y-.44))
        self.wait = error > (.07 if self.wait else .16)
        self.speed += clamp((.24 if walk and not self.wait else 0)-self.speed,1.2*DT)
        self.phase += DT*2
        for i,pair in enumerate(self.legs):
            phase = (self.phase+[0,.5,.5,0][i])%1
            stride = self.speed*.30
            if phase<.6:
                x,lift = stride*(.5-phase/.6),0
            else:
                u = (phase-.6)/.4
                x,lift = stride*(u-.5),.04*math.sin(math.pi*u)*min(1,self.speed/.2)
            for motor,target in zip(pair,angles(x,.356-lift)):
                motor.rate = clamp(65*(motor.b.angle-motor.a.angle-target),10)
        ax = clamp(12*dx+5*(self.speed-air.velocity.x),3)
        tilt = -math.atan2(ax,9.81)
        force = air.mass*(9.81+16*dy-7*air.velocity.y)/2
        diff = air.moment*(100*(tilt-air.angle)-17*air.angular_velocity)/.4
        for sign in [-1,1]:
            air.apply_force_at_local_point((0,max(0,min(13,force+sign*diff))),(sign*.2,0))
        self.space.step(DT)

    def frame(self,t):
        def pose(b):
            return [*b.position,b.angle]
        return dict(t=t,dog=pose(self.dog),drone=pose(self.air),waiting=self.wait,
                    links=[pose(m.b) for pair in self.legs for m in pair])

def simulate(seconds=12,push=True):
    team = Team()
    frames = []
    for tick in range(round(seconds/DT)):
        t = tick*DT
        if push and tick==5*240:
            team.air.apply_impulse_at_local_point((-.95,0))
        team.step(2<=t<seconds-2)
        if tick%8==7:
            frames.append(team.frame(t+DT))
    return frames

if __name__=='__main__':
    frames = simulate()
    Path('results/balance.json').write_text(json.dumps(frames))
    for f in frames[29::30]:
        print(f['t'],*[round(v,3) for v in f['dog']+f['drone']],f['waiting'])
    print('wait frames',sum(f['waiting'] for f in frames))
