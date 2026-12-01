"""Draw the reference four-guide direct-DFG circuit using the archived optical symbols.

From the repository root, run /usr/bin/python3 design/fourier64-direct-dfg/draw_optical_layout.py.
The SVG uses editable geometry. Cairo and librsvg supply the optional PDF/PNG exports.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'results/multiplier-3h/post-window-width'))
from draw_fourier64 import (
    BUS, EDGE, IDLER, INK, MUTED, NATIVE, PUMP, Sheet, amp, comb,
    coupler, filter_, gate, grating, phase, route, spiral,
)

W, H = 1640, 1300
s = Sheet(W, H, 'Four-guide direct DFG Fourier multiplier',
          'A four-way splitter sends one 64-tooth optical input through four folded DFG '
          'branches. The enlarged branch shows native data and idler return gates, both '
          'facet routers, the 770 nm mask storage and coherent replenishment path. '
          'Three cyclic registers and a bypass align four idlers for coherent summation.')
# Keep inherited palette and component geometry across the Fourier-MVM drawings.
PANEL = '#f7fafb'


def text(x, y, label, size=17, color=INK, weight=400, align='start'):
    s.txt(x, y, label, size, color, weight, align)


def track(pts, color, rad=9, scale=.84):
    route(s, pts, color, rad, scale)


def wire(x1, x2, y, color, scale=.84):
    track([(x1,y),(x2,y)], color, scale=scale)


def arrow(x, y, color, direction=1, scale=1):
    w, h = 9*scale, 4.8*scale
    s.path(f'M {x-w*direction} {y-h} L {x} {y} L {x-w*direction} {y+h} Z',color,.5,color)


def pin(x, y, color):
    s.add(f'<circle cx="{x}" cy="{y}" r="3.3" fill="white" stroke="{color}" stroke-width="2"/>')


def label(x,y,name,sub=None,align='start'):
    text(x,y,name,16,INK,650,align)
    if sub:
        text(x,y+20,sub,14,MUTED,400,align)


def caption(x,y,main,sub):
    text(x,y,main,19,INK,650)
    for i,line in enumerate(sub):
        text(x,y+25+i*22,line,16,MUTED)


def rule(y):
    s.path(f'M42 {y} H{W-42}',EDGE,1.3)


def phase_shift(x, y, shift):
    wire(x,x+108,y,IDLER)
    if shift:
        # Short and long arms of a timed demultiplexer/multiplexer.
        track([(x+10,y),(x+10,y-14),(x+78,y-14),(x+78,y)],IDLER,4,.65)
        for xx in (x+10,x+78):
            s.rect(xx-3,y-3,6,6,'#dcb397','#935f46',1,.8)
    phase(s,x+85,y,18)


def tree(ys, first, second, trunk, color, reverse=False):
    """Three fixed 1:2 Y junctions, mirrored to form the coherent output tree."""
    sign = -1 if reverse else 1
    mid = (ys[0]+ys[-1])/2
    for pair in (ys[:2],ys[2:]):
        half = sum(pair)/2
        s.core(f'M{trunk} {mid} C{trunk+20*sign} {mid}, {first-21*sign} {half}, {first} {half}',color,.90)
        for yy in pair:
            s.core(f'M{first} {half} C{first+20*sign} {half}, {second-15*sign} {yy}, {second} {yy}',color,.90)
    return mid


# Overview
text(44,63,'Four-guide direct DFG multiplier',40,INK,700)
text(46,97,'64 × 64 signed-real Fourier MVM  ·  1.200 ns vector issue period  ·  25 GHz optical grid',20,MUTED)
for x,yy,c,name in [(1131,43,NATIVE,'Data · 1540 nm'),(1381,43,IDLER,'Idler · 1540 nm'),
                     (1131,75,PUMP,'Weight · 770 nm'),(1381,75,BUS,'Joint guide')]:
    wire(x,x+26,yy-5,c)
    text(x+36,yy,name,16,MUTED)
rule(121)
text(45,156,'Input and fanout',18,INK,650)
text(393,156,'Four folded nonlinear guides',18,INK,650)
text(843,156,'Cyclic registers',18,INK,650)
text(1189,156,'Native output stage',18,INK,650)

ys=[214,288,362,436]
for j,y in enumerate(ys):
    s.rect(387,y-29,424,58,PANEL,'#dbe4e8',5,1)
    # Labels sit above the physical lane; text and guides have separate baselines.
    text(398,y-7,f'Guide {chr(65+j)}',16,INK,680)
    text(494,y-7,f'Orders {16*j}–{16*j+15}',14,MUTED)
    wire(384,613,y+8,NATIVE)
    wire(609,728,y+8,BUS)
    wire(714,815,y+8,IDLER)
    grating(s,606,y+8,80,'DFG',.74)
    track([(715,y+8),(715,y+21),(598,y+21),(598,y+8)],IDLER,4,.52)
    # Weight inputs are independent packet trains on four separate rails.
    track([(750,y-14),(614,y-14),(600,y+8),(609,y+8)],PUMP,4,.69)
    arrow(718,y-14,PUMP,-1,.73)
    text(757,y-9,f'P{chr(65+j)}',13,PUMP,600)
    wire(811,846,y+8,IDLER)
    phase_shift(846,y+8,10*j)
    text(965,y-4,'Bypass' if j==0 else f'{10*j} ps',16,IDLER,620)
    wire(954,1058,y+8,IDLER)
fig_ys=[y+8 for y in ys]
mid=tree(fig_ys,311,380,244,NATIVE)
for y in fig_ys:
    wire(380,389,y,NATIVE)
tree(fig_ys,1107,1058,1174,IDLER,True)
wire(48,90,mid,NATIVE)
wire(132,180,mid,NATIVE)
wire(222,244,mid,NATIVE)
pin(48,mid,NATIVE)
comb(s,53,mid-9,NATIVE,9)
# Guard generator: a time-gated tap and one-period delay in a common input rail.
gate(s,90,mid+5,NATIVE,42,5)
track([(132,mid+10),(138,mid+10),(138,mid+32),(171,mid+32),(171,mid+10),(180,mid+10)],NATIVE,4,.74)
gate(s,180,mid+5,NATIVE,42,5)
text(47,mid-55,'Input x',19,INK,650)
text(47,mid-32,'64 teeth · 40 ps',16,MUTED)
text(48,mid+61,'Gated splitter + timed merger',14,MUTED)
text(48,mid+81,'40 ps arm delay difference',14,MUTED)
text(246,mid+103,'1:4 splitter',14,MUTED)
# Three balanced junctions perform coherent optical summation.
text(1085,mid+103,'4:1 coherent sum',14,MUTED)
for y in (fig_ys[0], fig_ys[-1]):
    arrow(1052,y,IDLER,1,.72)
wire(1174,1259,mid,IDLER)
wire(1259,1578,mid,NATIVE)
s.rect(1195,mid-10,60,20,'#e4eeef','#647e88',2)
s.path(f'M1201 {mid+2} C1216 {mid+2} 1222 {mid-4} 1230 {mid-4} H1249',IDLER,1.5)
s.path(f'M1201 {mid-3} C1219 {mid-3} 1230 {mid+4} 1249 {mid+4}',NATIVE,1.5)
amp(s,1287,mid,42,15)
filter_(s,1363,mid,46,NATIVE)
gate(s,1452,mid,NATIVE,54,5)
arrow(1576,mid,NATIVE)
pin(1586,mid,NATIVE)
text(1225,mid-30,'Mode router',14,MUTED,500,'middle')
text(1309,mid+35,'SOA',14,MUTED,500,'middle')
text(1386,mid-30,'Band filter',14,MUTED,500,'middle')
text(1479,mid+35,'Shutter',14,MUTED,500,'middle')
text(1593,mid-40,'Output y',19,INK,650,'end')
text(1593,mid+76,'64 native teeth · 40 ps',16,MUTED,400,'end')
text(394,490,'16 visits per guide · a different 127-tooth pump mask at each visit',16,MUTED)
text(45,526,'Each branch contributes to every output tooth. The four phase-aligned fields sum to the programmed matrix product.',18,INK)
text(1592,526,'29 switch sites with the two-gate guard',15,MUTED,500,'end')
rule(548)

text(44,594,'Inside one folded branch',30,INK,700)
text(45,624,'Shown for the 1.200 ns schedule. Four identical circuits carry independently programmed weight trains.',17,MUTED)

# One folded branch, all three optical circuits
pg,sg,ig=761,881,1021
main=950
xleft,xright=296,1194
# Circulating 770 nm rail: complete native WDM-to-WDM geometry drawn below.
# Returning and injected pulse occupy the two ports of a fixed directional coupler.
track([(916,main-10),(949,main-10),(949,pg),(1389,pg),(1389,694),
       (276,694),(276,pg-6),(xleft,pg-6)],PUMP,10,.93)
wire(62,xleft,pg+6,PUMP)
coupler(s,xleft,pg,PUMP,59,6)
track([(355,pg-6),(656,pg-6),(656,main-10),(713,main-10)],PUMP,9,.93)
wire(355,383,pg+6,PUMP,.60)
s.path(f'M383 {pg+2} l4 4 -4 4',PUMP,1.6)
# Walk through the return in reverse x: filter, flush gate, store, phase trim.
filter_(s,1123,694,46,PUMP)
gate(s,931,694,PUMP,67,5)
spiral(s,639,694,141,PUMP,10)
phase(s,466,694,48)
arrow(1050,694,PUMP,-1)
arrow(548,694,PUMP,-1)
arrow(1275,pg,PUMP,1)
arrow(456,pg-6,PUMP,1)
text(1146,665,'Return filter',15,MUTED,500,'middle')
text(964,665,'Flush gate',15,MUTED,500,'middle')
text(710,665,'Mask-train delay',15,MUTED,500,'middle')
text(490,665,'Phase trim',15,MUTED,500,'middle')
text(65,pg-17,'Weight write / top-up',17,PUMP,650)
text(65,pg+35,'127 pump teeth per mask',14,MUTED)
text(387,pg+37,'Fixed coherent coupler',15,MUTED,500,'middle')
text(1065,pg-15,'Residual pump to next vector',16,PUMP,550)
# Data and idler occupy orthogonal native modes; never joined on a passive tree inside the loop.
# Each timing switch uses separate add/return and drop/recirculate ports.
track([(1264,sg-6),(1284,sg-6),(1284,827),(260,827),(260,sg-6),(xleft,sg-6)],NATIVE,10,.9)
wire(62,xleft,sg+6,NATIVE)
gate(s,xleft,sg,NATIVE,68,6)
wire(364,481,sg+6,NATIVE)
track([(481,sg+6),(539,sg+6),(539,main-6),(582,main-6)],NATIVE,11,.9)
track([(1032,main-6),(1091,main-6),(1091,sg+6),(xright,sg+6)],NATIVE,10,.9)
gate(s,xright,sg,NATIVE,70,6)
wire(1264,1460,sg+6,NATIVE)
s.path(f'M1461 {sg-1} l5 7 -5 7',NATIVE,1.8)
spiral(s,737,827,110,NATIVE,10)
arrow(605,827,NATIVE,-1)
arrow(1138,827,NATIVE,-1)
arrow(463,sg+6,NATIVE)
text(65,sg-14,'Data from splitter',17,NATIVE,650)
text(65,sg+35,'1540 nm · data mode',14,MUTED)
text(330,sg+34,'Data add',15,MUTED,500,'middle')
text(1228,sg+34,'Data drop',15,MUTED,500,'middle')
text(1335,sg-13,'Clear after visit 16',15,MUTED)
text(987,817,'333.333 ps data lap',16,NATIVE,550)
# Idler-return clockwise sketch with a shorter route than the data, as the timing labels specify.
track([(1264,ig+6),(1310,ig+6),(1310,1090),(260,1090),(260,ig+6),(xleft,ig+6)],IDLER,10,.9)
wire(62,xleft,ig-6,IDLER)
gate(s,xleft,ig,IDLER,68,6)
track([(364,ig-6),(541,ig-6),(541,main+6),(582,main+6)],IDLER,10,.9)
track([(1032,main+6),(1091,main+6),(1091,ig-6),(xright,ig-6)],IDLER,10,.9)
gate(s,xright,ig,IDLER,70,6)
wire(1264,1564,ig-6,IDLER)
arrow(1558,ig-6,IDLER)
pin(1567,ig-6,IDLER)
text(65,ig-21,'Idler reset',17,IDLER,650)
text(65,ig+28,'Empty at visit 1',14,MUTED)
text(330,ig-29,'Idler add',15,MUTED,500,'middle')
text(1228,ig-29,'Idler drop',15,MUTED,500,'middle')
text(1340,ig-28,'Release on visit 16',16,IDLER,600)
text(1340,ig+19,'To branch register and trim',14,MUTED)
arrow(944,1090,IDLER,-1)
arrow(465,1090,IDLER,-1)
spiral(s,727,1090,110,IDLER,10)
text(887,1076,'332.708 ps idler lap',16,IDLER,550)
# Separate orthogonal-mode multiplexing from color addition on each guide facet.
for x in (579,971):
    s.rect(x,main-15,63,30,'#e5eff1','#708895',3)
    for off,c in ((-5,NATIVE),(5,IDLER)):
        s.path(f'M{x+4} {main+off} C{x+21} {main+off} {x+38} {main-off} {x+58} {main-off}',c,1.6)
wire(642,706,main,BUS)
wire(918,971,main,BUS)
for x in (705,900):
    s.rect(x,main-10,33,20,'#f1e7d8','#ab8759',2)
    s.path(f'M{x+3} {main-5} Q{x+12} {main-5} {x+16} {main} H{x+28}',PUMP,1.6)
    s.path(f'M{x+3} {main+4} H{x+28}',BUS,1.6)
wire(738,900,main,BUS)
grating(s,761,main,119,'DFG',1.18)
text(821,main-38,'Type-II DFG',21,INK,700,'middle')
text(821,main+44,'Poled nonlinear guide',15,MUTED,400,'middle')
text(607,main+37,'Mode mux',14,MUTED,400,'middle')
text(718,main-23,'WDM add',14,MUTED,400,'middle')
text(918,main-23,'WDM drop',14,MUTED,400,'middle')
text(1004,main+37,'Mode demux',14,MUTED,400,'middle')
for x,y,c in ((62,pg+6,PUMP),(62,sg+6,NATIVE),(62,ig-6,IDLER)):
    pin(x,y,c)
# The paired register/trim is represented once per branch in the top view.
rule(1124)
caption(45,1160,'Native accumulation',[
    'A 0.625 ps data–idler slip advances the Fourier phase',
    'each lap. All 16 visits contribute to every output tooth.',
    'Visit 1 to visit 16 takes 5.000 ns before retiming.'])
caption(591,1160,'Pump reuse',[
    'Each of four rails stores 16 masks in time slots.',
    'A residual pump pulse returns to the same mask',
    'slot one vector period later, after 1.200 ns.'])
caption(1130,1160,'Port restoration',[
    'Three cyclic registers and a matched bypass align',
    'the four 40 ps packets. Gain, filtering and the',
    'output shutter restore the native optical handoff.'])
rule(1254)
text(44,1281,'Optical connections and timing are schematic. Physical dimensions are given in the companion floorplan.',14,MUTED)
text(1594,1281,'Fourier MVM  /  direct native DFG',14,MUTED,600,'end')

# Static vector master and a print-ready PDF retain line art and searchable labels.
out=HERE/'optical-layout.svg'
out.write_text('\n'.join(s.s+['</svg>'])+'\n')
if __name__=='__main__':
    try:
        import cairo
        import gi
        gi.require_version('Rsvg','2.0')
        from gi.repository import Rsvg
    except ImportError:
        print(f'Wrote {out.name}. Use the system Python with librsvg and pycairo to export PDF/PNG.')
    else:
        svg=Rsvg.Handle.new_from_file(str(out))
        viewport=Rsvg.Rectangle()
        viewport.x=viewport.y=0
        viewport.width=W
        viewport.height=H
        pdf=cairo.PDFSurface(str(out.with_suffix('.pdf')),W*.72,H*.72)
        ctx=cairo.Context(pdf)
        ctx.scale(.72,.72)
        svg.render_document(ctx,viewport)
        pdf.finish()
        png=cairo.ImageSurface(cairo.FORMAT_ARGB32,W,H)
        svg.render_document(cairo.Context(png),viewport)
        png.write_to_png(str(out.with_suffix('.png')))
