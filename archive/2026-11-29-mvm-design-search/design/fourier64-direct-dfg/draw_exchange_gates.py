"""Draw the checked four-port exchange alternative. Run with /usr/bin/python3."""
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'results/multiplier-3h/post-window-width'))
from draw_fourier64 import Sheet, route, grating, gate, spiral, coupler, INK, MUTED, EDGE, NATIVE, IDLER, PUMP, BUS

record=json.loads((ROOT/'results/native-dfg-layout/topology/exchange.json').read_text())
assert (record['old_gate_count'],record['optimized_gate_count']) == (28,20)
# A physically separated guard splitter and timed merger add one site to both counts.
guard_sites=2
reference_sites=record['old_gate_count']+guard_sites-1
revised_sites=record['optimized_gate_count']+guard_sites-1
calendar=record['schedule']
rows=calendar['chronological_row']
assert [(r['data_gate'],r['idler_gate']) for r in (rows[0],rows[1],rows[15],rows[16],rows[17])]==[
    ('inject','accumulate'),('circulate','accumulate'),('circulate','release'),('dump','dump_again'),('dump','dump_again')]
W,H=1420,890
s=Sheet(W,H,'Two exchange switches in one direct DFG branch',
        'A pre-guide two-by-two data switch injects or circulates data. A separate post-guide '
        'two-by-two idler switch circulates or releases the idler. Two dark clearing slots '
        'drain residuals. Four branches use eight native exchange switches and thirteen other switches.')
def t(x,y,a,size=16,c=INK,weight=400,align='start'):
    s.txt(x,y,a,size,c,weight,align)
def p(pts,c,scale=.96,rad=9):
    route(s,pts,c,rad,scale)
def line(x1,x2,y,c,scale=.96):
    p([(x1,y),(x2,y)],c,scale)
def pin(x,y,c):
    s.add(f'<circle cx="{x}" cy="{y}" r="3" fill="white" stroke="{c}" stroke-width="2"/>')
def arrow(x,y,col,d=1):
    s.path(f'M{x-9*d} {y-4} L{x} {y} L{x-9*d} {y+4} Z',col,1,col)
def rule(y):
    s.path(f'M40 {y} H{W-40}',EDGE,1.2)
def facetr(x,yy):
    s.rect(x,yy-12,47,24,'#e8eff0','#6f8791',2)
    s.path(f'M{x+3} {yy-5} C{x+20} {yy-5} {x+29} {yy+5} {x+44} {yy+5}',NATIVE,1.5)
    s.path(f'M{x+3} {yy+5} C{x+20} {yy+5} {x+29} {yy-5} {x+44} {yy-5}',IDLER,1.5)
def wdm(x,yy):
    s.rect(x,yy-10,32,20,'#f0e7db','#a98a62',2)
    s.path(f'M{x+2} {yy-5} Q{x+12} {yy-5} {x+16} {yy} H{x+28}',PUMP,1.5)
    s.path(f'M{x+2} {yy+4} H{x+28}',BUS,1.5)

t(40,59,'One exchange switch per native loop',38,INK,700)
t(42,94,f'Four-guide direct DFG multiplier  ·  {reference_sites} to {revised_sites} switch sites  ·  one representative branch',20,MUTED)
for x,c,name in ((994,NATIVE,'Data'),(1105,IDLER,'Idler'),(1215,PUMP,'Weight')):
    line(x,x+26,54,c)
    t(x+35,60,name,16,MUTED)
rule(117)

gy=350
# Residual pump returns to the coherent coupler for the next vector's matching mask.
p([(823,gy-9),(850,gy-9),(850,157),(580,157),(580,183),(604,183)],PUMP,.82)
p([(652,183),(658,183),(658,gy-9),(619,gy-9)],PUMP,.82)
line(472,604,195,PUMP,.82)
coupler(s,604,189,PUMP,48,6)
line(652,675,195,PUMP,.65)
arrow(757,157,PUMP,-1)
pin(472,195,PUMP)
t(710,145,'1.200 ns pump return',15,PUMP,600,'middle')
t(473,182,'Mask top-up',15,PUMP,600)
t(685,198,'770 nm',14,PUMP)
# Four data-switch ports: upper-left native return, lower-left fresh, upper-right guide, lower-right dump.
p([(926,gy-5),(970,gy-5),(970,232),(223,232),(223,279),(271,279)],NATIVE)
line(46,271,303,NATIVE)
pin(46,303,NATIVE)
gate(s,271,291,NATIVE,99,12)
p([(370,279),(444,279),(488,gy-5),(540,gy-5)],NATIVE)
line(370,424,303,NATIVE)
s.path('M425 297 l5 6 -5 6',NATIVE,1.7)
spiral(s,728,232,86,NATIVE,8)
arrow(520,232,NATIVE,-1)
t(684,251,'333.333 ps data lap',15,NATIVE,500)
t(47,287,'Fresh guarded data',16,NATIVE,600)
t(320,263,'Data exchange',18,NATIVE,650,'middle')
t(411,324,'Dump',15,MUTED,400,'middle')
t(316,326,'2 × 2',14,MUTED,500,'middle')
# Complementary modes entering and leaving the guide; two facet routers plus two dichroics.
facetr(540,gy)
line(587,616,gy,BUS)
wdm(616,gy)
line(648,814,gy,BUS)
grating(s,680,gy,100,'DFG',1.2)
wdm(810,gy)
line(842,879,gy,BUS)
facetr(879,gy)
t(730,324,'Type-II DFG',20,INK,700,'middle')
t(565,379,'Mode mux',14,MUTED,400,'middle')
t(634,379,'WDM',14,MUTED,400,'middle')
t(826,379,'WDM',14,MUTED,400,'middle')
t(902,379,'Mode demux',14,MUTED,400,'middle')
# Four idler-switch ports: upper-left idler from guide, lower-left vacuum, upper-right return, lower-right release.
p([(926,gy+5),(975,gy+5),(975,398),(1040,398)],IDLER)
line(922,1040,422,IDLER)
pin(922,422,IDLER)
gate(s,1040,410,IDLER,99,12)
p([(1139,398),(1240,398),(1240,487),(497,487),(497,gy+5),(540,gy+5)],IDLER)
line(1139,1341,422,IDLER)
arrow(1337,422,IDLER)
pin(1345,422,IDLER)
spiral(s,755,487,88,IDLER,8)
arrow(645,487,IDLER,-1)
t(1090,378,'Idler exchange',18,IDLER,650,'middle')
t(1088,446,'2 × 2',14,MUTED,500,'middle')
t(923,446,'Dark input',15,IDLER,550)
t(1347,450,'To register',15,IDLER,600,'end')
t(865,478,'332.708 ps idler lap',15,IDLER,500)
t(46,458,'The guide has one data exchange at its input',17,INK,600)
t(46,482,'and one idler exchange at its output.',17,INK,600)
rule(516)

t(41,550,'Optical states for one vector',24,INK,650)
t(41,578,'Bar connects upper → upper and lower → lower. Cross connects upper → lower and lower → upper.',16,MUTED)
cols=(46,188,590,1200)
for x,label in zip(cols,['Visit','Data exchange','Idler exchange','Pump']):
    t(x,621,label,16,MUTED,650)
rule(632)
table=[
 ('0','Cross · fresh data → guide, return → dump','Bar · newly generated idler → return','Mask 1'),
 ('1–14','Bar · returning data → guide','Bar · accumulating idler → return','Masks 2–15'),
 ('15','Bar · returning data → guide','Cross · final idler → register, dark input → return','Mask 16'),
 ('16–17','Cross · residual data → dump, dark input → guide','Cross · residual idler → output, shutter closed','Dark slots')]
for i,row in enumerate(table):
    yy=666+38*i
    for j,(x,a) in enumerate(zip(cols,row)):
        t(x,yy,a,15 if j in (1,2) else 16,INK if j==0 else MUTED,650 if j==0 else 400)
    if i<3: s.path(f'M42 {yy+13} H{W-40}',EDGE,.7)
rule(806)
t(41,838,'Switch inventory',17,INK,650)
t(218,838,'8 native exchange  +  4 pump flush  +  6 cyclic register  +  2 input guard  +  1 output shutter  =  21 switches',16,INK)
t(41,868,'Zero-based visits. Earlier counts of 28 and 20 included one guard site. The timed splitter and merger add one site to both circuits.',14,MUTED)
out=HERE/'exchange-gates.svg'
out.write_text('\n'.join(s.s+['</svg>'])+'\n')
if __name__=='__main__':
    import cairo
    import gi
    gi.require_version('Rsvg','2.0')
    from gi.repository import Rsvg
    svg=Rsvg.Handle.new_from_file(str(out))
    view=Rsvg.Rectangle()
    view.x=view.y=0
    view.width=W
    view.height=H
    pdf=cairo.PDFSurface(str(out.with_suffix('.pdf')),W*.72,H*.72)
    ctx=cairo.Context(pdf)
    ctx.scale(.72,.72)
    svg.render_document(ctx,view)
    pdf.finish()
