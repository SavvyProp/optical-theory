"""Reproduce the spatial DFG floor-independent optical schematic."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[2]/'design/spatial-dfg64'
plt.rcParams.update({'svg.fonttype':'none','font.family':'DejaVu Sans'})
fig,ax=plt.subplots(figsize=(14.3,7.9))
ax.set(xlim=(0,15),ylim=(0,8.2));ax.set_aspect('equal');ax.axis('off')
ink='#142a3b';data='#146c86';idler='#935321';pump='#71509d';gray='#536877'
def label(x,y,s,size=10,c=ink,**kw):ax.text(x,y,s,fontsize=size,color=c,ha=kw.pop('ha','center'),va=kw.pop('va','center'),**kw)
def box(x,y,w,h,s,c=ink,fc='white',size=9):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.08',lw=1.5,edgecolor=c,facecolor=fc,zorder=2))
    label(x+w/2,y+h/2,s,size,c,zorder=3)
def arrow(x,y,z,v,c,ms=11):
    ax.add_patch(FancyArrowPatch((x,y),(z,v),arrowstyle='-|>',mutation_scale=ms,color=c,lw=1.45,zorder=1,shrinkA=0,shrinkB=1))
def line(xs,ys,c,style='-'):
    ax.plot(xs,ys,color=c,linestyle=style,lw=1.35,zorder=1)
label(.16,7.88,'64 × 64 spatial DFG multiplier',20,ha='left',weight='bold')
label(.19,7.45,'Eight nonlinear guides process one native 64-tooth vector in eight visits.',11,ha='left',c=gray)
box(.25,4.95,1.23,1.05,'Native input\n64 teeth',data,'#e2f2f5')
arrow(1.53,5.47,1.87,5.47,data)
box(1.92,4.95,1.73,1.05,'50:50 split\n40 ps delay\ntimed merge',data,'#edf6f7')
arrow(3.70,5.47,4.06,5.47,data)
box(4.11,4.84,1.65,1.26,'Cyclic input\nrouter\n8 residues',data,'#e2f2f5')
line([5.80,6.0,6.0],[5.47,5.47,6.7],data);line([6,6],[4.21,5.47],data)
ax.add_patch(Rectangle((6.28,3.74),3.08,3.30,facecolor='#f5f8fa',edgecolor='#aabcc6',lw=1))
for i,y in enumerate([6.65,6.30,5.95,5.60,5.25,4.90,4.55,4.20]):
    arrow(6.,y,6.43,y,data,8)
    box(6.46,y-.11,.62,.22,'S'+str(i),data,'white',7)
    line([7.09,7.35],[y,y],data)
    box(7.39,y-.11,1.03,.22,'DFG '+str(i),pump,'#f2edf8',7)
    line([8.44,8.68],[y,y],idler)
    box(8.72,y-.11,.45,.22,'I'+str(i),idler,'white',7)
    line([9.20,9.64],[y,5.45],idler)
label(7.82,3.88,'local idler registers',8,c=gray)
box(9.69,4.92,1.49,1.08,'Balanced\n8:1 star',idler,'#fcf0e5')
arrow(11.22,5.45,11.58,5.45,idler)
box(11.62,4.92,1.32,1.08,'SOA + band\nselector',idler,'#fcf0e5')
arrow(12.99,5.45,13.28,5.45,idler)
box(13.32,4.92,1.30,1.08,'Native output\n64 teeth',data,'#e2f2f5')
label(10.43,6.22,'Output shutters open\nafter visit eight',8.5,c=gray)
label(.24,3.60,'Optical paths at one guide',14,ha='left',weight='bold')
box(.36,1.88,2.34,.67,'Signal from preceding site',data,'#e2f2f5')
arrow(2.75,2.21,5.17,2.21,data)
box(5.22,1.66,1.69,1.12,'Type-II DFG\ntwo native modes',pump,'#f2edf8')
arrow(6.96,2.21,9.06,2.21,data)
box(9.12,1.88,2.56,.67,'Signal to next site',data,'#e2f2f5')
label(10.25,1.48,'Lap delay includes the site-to-site\nphase shift; site 7 returns to site 0.',8,c=gray)
line([6.60,6.60,7.58,7.58,4.70,4.70],[1.61,1.30,1.30,.62,.62,1.88],idler)
arrow(4.70,1.88,5.18,1.88,idler,9)
label(6.15,.86,'Idler stays at this site',8.5,c=idler)
line([5.68,5.68,3.13],[2.83,3.17,3.17],pump);arrow(5.68,3.16,5.68,2.82,pump,9)
line([6.50,6.50,8.12],[2.82,3.17,3.17],pump);arrow(7.53,3.17,8.14,3.17,pump,9)
line([8.18,8.42,8.42,3.13,3.13],[3.17,3.17,3.40,3.40,3.17],pump,'--')
label(11.37,3.19,'External pump loop, fresh top-up and phase lock',9,c=pump)
label(11.73,.75,'Each working mask can occupy 127 teeth.\nThe output uses the input carrier grid,\nphase convention and packet duration.',9,c=gray)
fig.tight_layout(pad=.2);fig.savefig(OUT/'optical-layout.svg',format='svg',bbox_inches='tight',pad_inches=.12)
