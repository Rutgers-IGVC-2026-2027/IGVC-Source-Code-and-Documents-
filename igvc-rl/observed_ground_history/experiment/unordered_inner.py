"""Judge-only target accounting: fixed route endpoints, either inner visit order.

This never enters the controller app. It changes no geometric, speed, finish,
collision, contact, deadline, full-body or autonomous-stop condition.
"""
import math
class UnorderedInnerVisits:
    def __init__(self,targets,radius):
        if len(targets)!=4:raise ValueError('expected two route endpoints and two inner targets')
        self.targets=targets;self.radius=radius;self.hit_times=[None]*4;self.count=0
    def update(self,t,x,y):
        if self.count==4:return
        pending=[0] if self.count==0 else [i for i in (1,2) if self.hit_times[i] is None] if self.count<3 else [3]
        inside=[i for i in pending if math.hypot(x-self.targets[i]['x_m'],y-self.targets[i]['y_m'])<=self.radius]
        if inside:
            i=min(inside,key=lambda i:(math.hypot(x-self.targets[i]['x_m'],y-self.targets[i]['y_m']),i))
            self.hit_times[i]=t;self.count+=1
