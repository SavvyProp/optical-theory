"""Generate the proposed 14-switch static-input Fourier branch variant."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'results/multiplier-3h/post-window-width'))
from draw_fourier64 import Sheet, route, grating, gate, phase, spiral, amp, filter_, INK, MUTED, EDGE, NATIVE, IDLER, PUMP, BUS

W,H=1460,915
s=Sheet(W,H,'Proposed static-input direct DFG multiplier',
        'A fixed beam splitter, a one-period optical delay, and a timed merger form '
        'two consecutive native packets. Four different fixed path delays expose '
        'different phases of that signal through simultaneously opened data exchange '
        'gates. Each folded DFG branch applies sixteen weights. All four outputs are '
        'combined after phase trimming, with no switched cyclic output registers.')
def t(x,y,title,sz=16,c=INK,wt=400,a='start'):
    s.txt(x,y,title,sz,c,wt,a)
def p(pts,c,scale=.84,rad=8):
    route(s,pts,c,rad,scale)
def wire(x1,x2,y,c,scale=.84):
    p([(x1,y),(x2,y)],c,scale)
def pin(x,y,c):
    s.add(f'<circle cx="{x}" cy="{y}" r="3" fill="white" stroke="{c}" stroke-width="2"/>')
def shape(x,y,c,d=1):
    s.path(f'M{x-8*d} {y-4} L{x} {y} L{x-8*d} {y+4} Z',c,1,c)
def rule(y):
    s.path(f'M38 {y} H{W-38}',EDGE,1.2)
def tree(ys,trunk,half,leaf,c):
    mid=sum(ys)/len(ys)
    sign=1 if leaf>trunk else -1
    for pair in (ys[:2],ys[2:]):
        yy=sum(pair)/len(pair)
        s.core(f'M{trunk} {mid} C{trunk+18*sign} {mid} {half-10*sign} {yy} {half} {yy}',c,.84)
        for yp in pair:
            s.core(f'M{half} {yy} C{half+18*sign} {yy} {leaf-11*sign} {yp} {leaf} {yp}',c,.84)

t(40,57,'Static input delays for the four-guide multiplier',38,INK,700)
t(42,92,'Proposed 14-switch branch schedule  ·  64 × 64 signed-real MVM  ·  1.200 ns issue period',20,MUTED)
rule(116)
for x,label in [(42,'Shared packet generator'),(507,'Input delay'),(684,'Four folded DFG branches'),(1155,'Native handoff')]:
    t(x,149,label,17,INK,650)

ys=[198,272,346,420]
mid=sum(ys)/4
# Passive 50:50 input split and a timed splice. The relative phase of the
# delayed copy is calibrated before the two packets reach the four-way splitter.
wire(44,105,mid,NATIVE)
pin(44,mid,NATIVE)
s.core(f'M105 {mid} C124 {mid} 127 {mid-15} 145 {mid-15} H241',NATIVE,.85)
p([(105,mid),(120,mid),(144,mid+22),(144,mid+41),(226,mid+41),(226,mid-3),(241,mid-3)],NATIVE)
phase(s,176,mid+41,24)
gate(s,241,mid-9,NATIVE,49,6)
p([(290,mid-15),(307,mid-15),(307,mid),(368,mid)],NATIVE)
t(45,mid-64,'Input x',18,INK,650)
t(45,mid-42,'40 ps packet',15,MUTED)
t(107,mid-26,'Fixed 50:50 split',14,NATIVE,550)
t(93,mid+67,'+40 ps · phase trim',14,MUTED)
t(230,mid-38,'Timed merger',14,MUTED)
t(365,mid+97,'1:4 splitter',14,MUTED)
t(43,mid+127,'Two consecutive copies of x/√2',16,INK,550)
tree(ys,368,415,469,NATIVE)
tree(ys,1161,1113,1068,IDLER)
for j,yy in enumerate(ys):
    d=30-10*j
    wire(467,607,yy,NATIVE)
    if d:
        spiral(s,515,yy,56,NATIVE,8)
    t(543,yy+25,f'{d} ps',15,NATIVE,620,'middle')
    gate(s,625,yy,NATIVE,50,5)
    p([(607,yy),(616,yy),(616,yy-5),(625,yy-5)],NATIVE,.78,3)
    wire(675,722,yy-5,NATIVE,.74)
    # Collapsed pair of loop returns. The four-port switch connections are on the exchange sheet.
    p([(911,yy),(911,yy-15),(685,yy-15),(685,yy+11),(615,yy+11),(615,yy+5),(625,yy+5)],NATIVE,.55,3)
    p([(971,yy-5),(978,yy-5),(978,yy+16),(729,yy+16),(729,yy)],IDLER,.58,3)
    wire(720,939,yy,BUS,.85)
    grating(s,759,yy,102,'DFG',.87)
    t(718,yy+33,f'Guide {chr(65+j)}',13,INK,620,'end')
    p([(882,yy-27),(749,yy-27),(749,yy),(759,yy)],PUMP,.65,4)
    shape(844,yy-27,PUMP,-1)
    t(888,yy-23,f'P{chr(65+j)}',12,PUMP,620)
    gate(s,923,yy,IDLER,48,5)
    p([(971,yy+5),(1005,yy+5),(1005,yy),(1068,yy)],IDLER,.82,3)
    phase(s,1017,yy,26)
# Native output combiner and prepared port restoration.
wire(1161,1202,mid,IDLER)
s.rect(1197,mid-10,37,20,'#e7eff0','#71858d',2)
s.path(f'M1200 {mid-4} C1210 {mid-4} 1222 {mid+4} 1231 {mid+4}',NATIVE,1.5)
s.path(f'M1200 {mid+4} C1210 {mid+4} 1222 {mid-4} 1231 {mid-4}',IDLER,1.5)
wire(1234,1402,mid,NATIVE)
amp(s,1247,mid,28,11)
filter_(s,1299,mid,32,NATIVE)
gate(s,1348,mid,NATIVE,37,4)
pin(1411,mid,NATIVE)
t(1407,mid-33,'Output y',18,INK,650,'end')
t(1166,mid+44,'Router · SOA · filter · shutter',15,MUTED)
t(1092,mid+132,'Coherent sum',14,MUTED)
t(624,466,'Data exchange',14,MUTED,400,'middle')
t(809,466,'16 masks per guide',14,MUTED,400,'middle')
t(941,466,'Idler exchange',14,MUTED,400,'middle')
t(1046,466,'Phase trim',14,MUTED,400,'middle')
rule(487)

t(40,526,'One capture time, four input phases',25,INK,650)
t(42,554,'Each data exchange gate opens from 30.000 to 79.375 ps on the common clock.',17,MUTED)
# Local input coordinates of the portion selected by each branch.
x0,x1=179,922
xx=lambda t_: x0+(x1-x0)*t_/80
t(40,606,'Branch',15,MUTED,650)
t(944,606,'Selected input interval',15,MUTED,650)
for k in range(9):
    x=xx(10*k)
    s.path(f'M{x} 611 v148',EDGE,.85)
    t(x,606,f'{10*k}',14,MUTED,400,'middle')
for j,yy in enumerate((629,663,697,731)):
    begin=10*j
    end=begin+49.375
    t(43,yy+7,f'Guide {chr(65+j)}',16,INK,600)
    s.rect(x0,yy-5,x1-x0,15,'#eef3f6','none',2)
    s.rect(xx(begin),yy-5,xx(end)-xx(begin),15,'#b8d8e9','#4b789b',2,.85)
    t(944,yy+8,f'{begin:.3f} – {end:.3f} ps',15,NATIVE,550)
s.path(f'M{xx(40)} 611 V753',BUS,1.1,'none','stroke-dasharray="3 3"')
t(xx(20),776,'First 40 ps copy',14,MUTED,500,'middle')
t(xx(60),776,'Second 40 ps copy',14,MUTED,500,'middle')
t(1171,630,'Switch inventory',17,INK,650)
for i,a in enumerate(['8 native exchanges','4 pump flush gates','1 timed merger','1 output shutter']):
    t(1171,658+24*i,a,15,MUTED)
rule(795)
t(43,830,'Output alignment',17,INK,650)
t(235,830,'Advance the branch pump waveform by 0, 10, 20 or 30 ps to match its input phase. Calibrate the branch carrier phases.',16,INK)
t(43,866,'Optical budget',17,INK,650)
t(235,866,'Each branch takes a 49.375 ps slice across the two half-power copies. Pump energy and precision depend on launch amplitude and gate edges.',16,MUTED)
out=HERE/'static-input.svg'
out.write_text('\n'.join(s.s+['</svg>'])+'\n')
if __name__=='__main__':
    import cairo,gi
    gi.require_version('Rsvg','2.0')
    from gi.repository import Rsvg
    sv=Rsvg.Handle.new_from_file(str(out));vp=Rsvg.Rectangle()
    vp.x=vp.y=0;vp.width=W;vp.height=H
    pdf=cairo.PDFSurface(str(out.with_suffix('.pdf')),W*.72,H*.72)
    c=cairo.Context(pdf);c.scale(.72,.72);sv.render_document(c,vp);pdf.finish()
