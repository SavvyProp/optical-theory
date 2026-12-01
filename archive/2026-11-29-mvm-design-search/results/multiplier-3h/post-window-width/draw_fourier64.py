"""Draw the native 64×64 Fourier MVM circuit in the archive's photonic component style.

Run with Python 3. On Debian /usr/bin/python3 also exports PNG via GObject/librsvg.
"""
import math
from html import escape
from pathlib import Path

DEST = Path(__file__).resolve().parents[3] / 'design'
NATIVE, IDLER, PUMP, BUS = '#346e9d', '#157f75', '#a16c29', '#53677c'
INK, MUTED, PALE, EDGE = '#1e3041', '#526577', '#e5ebef', '#d5dfe5'
COLORS = {'SFG': ('#ddf0e9', '#86c4ae', '#3f8272'),
          'DFG': ('#ede6f4', '#b6a0cb', '#80658f')}

class Sheet:
    def __init__(self, width, height, title, description):
        self.w, self.h = width, height
        self.s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="DejaVu Sans, Arial, sans-serif" role="img" aria-labelledby="title desc">',
                  f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>']
        self.rect(0, 0, width, height, '#fff')
    def add(self, raw): self.s.append(raw)
    def rect(self,x,y,w,h,fill,stroke='none',r=0,sw=1):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
    def path(self,d,color,width=1,fill='none',extra=''):
        self.add(f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round" {extra}/>')
    def core(self,d,c=BUS,scale=1):
        self.path(d,'white',8*scale)
        self.path(d,PALE,6.3*scale)
        self.path(d,c,2.3*scale)
    def txt(self,x,y,t,size=16,c=INK,weight=400,anchor='start'):
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{weight}" text-anchor="{anchor}">{escape(t)}</text>')
    def label(self,x,y,title,detail=None,anchor='start',size=16):
        self.txt(x,y,title,size,INK,650,anchor)
        if detail: self.txt(x,y+20,detail,14,MUTED,400,anchor)
    def end(self,name):
        self.s.append('</svg>')
        path=DEST/(name+'.svg')
        path.write_text('\n'.join(self.s)+'\n')
        try:
            import gi
            gi.require_version('Rsvg','2.0')
            from gi.repository import Rsvg
            import cairo
        except ImportError:
            return
        svg=Rsvg.Handle.new_from_file(str(path))
        surface=cairo.ImageSurface(cairo.FORMAT_ARGB32,self.w,self.h)
        ctx=cairo.Context(surface)
        viewport=Rsvg.Rectangle()
        viewport.x=viewport.y=0
        viewport.width=self.w
        viewport.height=self.h
        svg.render_document(ctx,viewport)
        surface.write_to_png(str(path.with_suffix('.png')))

def route(s,points,c,rad=11,scale=1):
    """Waveguide through orthogonal waypoints with tangent curves at each corner."""
    d=f'M {points[0][0]} {points[0][1]}'
    for i in range(1,len(points)-1):
        x,y=points[i]; px,py=points[i-1]; nx,ny=points[i+1]
        l=math.hypot(px-x,py-y); r=math.hypot(nx-x,ny-y)
        a=min(rad,l/2,r/2)
        d+=f' L {x+(px-x)*a/l:.2f} {y+(py-y)*a/l:.2f} Q {x} {y} {x+(nx-x)*a/r:.2f} {y+(ny-y)*a/r:.2f}'
    d+=f' L {points[-1][0]} {points[-1][1]}'
    s.core(d,c,scale)

def rail(s,x1,y1,x2,y2,c,scale=1):
    s.core(f'M{x1} {y1} L{x2} {y2}',c,scale)

def arrow(s,x,y,c,d=1,sz=6):
    s.path(f'M{x-d*sz} {y-sz*.54} L{x} {y} L{x-d*sz} {y+sz*.54}',c,2)

def dump(s,x,y,c=BUS,side=1):
    s.path(f'M{x} {y-5} v10 m{3*side} -9 v8 m{3*side} -7 v6',c,2)

def coupler(s,x,y,c,w=66,h=13):
    """Two distinct directional-coupler rails. Ports are at y±h."""
    for sign in (-1,1):
        e=y+sign*h; j=y+sign*2.4
        d=f'M{x} {e} C{x+w*.20} {e} {x+w*.19} {j} {x+w*.37} {j} H{x+w*.63} C{x+w*.81} {j} {x+w*.80} {e} {x+w} {e}'
        s.core(d,c,.83)

def gate(s,x,y,c,w=80,h=11):
    """Balanced EO MZI comprising two directional couplers and one driven arm."""
    cw=w*.32
    coupler(s,x,y,c,cw,h)
    coupler(s,x+w-cw,y,c,cw,h)
    for z in (y-h,y+h): rail(s,x+cw,z,x+w-cw,z,c,.85)
    s.rect(x+cw+2,y-h-5,w-2*cw-4,3,'#ca9070',r=1)
    s.rect(x+cw+2,y-h+3,w-2*cw-4,3,'#ca9070',r=1)

def phase(s,x,y,w=45):
    for off in (-5,4):
        s.rect(x,y+off,w,2.4,'#b77c64',r=1)

def amp(s,x,y,w=40,h=15):
    s.path(f'M{x} {y-h} L{x+w} {y} L{x} {y+h} Z','#915a6a',1.4,'#f0dfe5')

def filter_(s,x,y,w=46,c=IDLER):
    # Corrugated inline section, representing a bounded optical passband.
    s.rect(x,y-8,w,16,'#f5f9fb','#8a9cab',2)
    s.path(f'M{x+2} {y+4} H{x+w*.23} Q{x+w*.30} {y+4} {x+w*.30} {y-4} H{x+w*.68} Q{x+w*.73} {y-4} {x+w*.73} {y+4} H{x+w-2}',c,1.8)

def grating(s,x,y,w,kind,scale=1):
    a,b,c=COLORS[kind]; h=20*scale; x0=x+w*.105; active=w*.79
    s.rect(x,y-h/2,w,h,'#e4eaf0','#617384',1.5)
    s.rect(x0,y-h/2+.5,active,h-1,a)
    for i in range(9):
        s.rect(x0+i*active/9,y-h/2+.6,active/18,h-1.2,b)
    for x1 in [x0,x0+active]: s.path(f'M{x1} {y-h/2} v{h}',c,1)

def spiral(s,x,y,w,c,amp_=13):
    # Folded section, depicted as periodic rounded serpentine segments.
    s.rect(x-.2,y-3.5,w+.4,7,'white')
    n=4; p=w/n; pts=[(x,y)]
    for i in range(n):
        a=x+p*i
        pts.extend([(a+p*.13,y),(a+p*.13,y-amp_),(a+p*.60,y-amp_),(a+p*.60,y)])
    pts.append((x+w,y))
    route(s,pts,c,4,.85)

def cyclic(s,x,y,w,height=9):
    # Routed envelope-preserving packet register, before the carrier trim.
    route(s,[(x,y),(x+3,y),(x+3,y-height),(x+w-3,y-height),(x+w-3,y),(x+w,y)],IDLER,3,.68)
    for xo in (x+2,x+w-4):
        s.rect(xo-2,y-2.8,5,5.6,'#e6b99c','#955e46',1,.75)


def wdm(s,x,y,w=74,gap=43,reverse=False,colors=(PUMP,NATIVE,IDLER)):
    # Cascaded wavelength-selective add/drop couplers. No per-tooth demultiplexing.
    def xx(i): return x+w-i if reverse else x+i
    for yy,c,sgn in [(y-gap,colors[0],-1),(y+gap,colors[2],1)]:
        end=39 if sgn==-1 else 57
        d=f'M{xx(0)} {yy} C{xx(end*.4)} {yy} {xx(end*.38)} {y+sgn*4} {xx(end*.72)} {y+sgn*4} H{xx(end)}'
        s.core(d,c,.85)
    s.core(f'M{xx(0)} {y} H{xx(w)}',colors[1],.9)
    s.core(f'M{xx(w*.78)} {y} H{xx(w)}',BUS,.9)

def comb(s,x,y,c,n=11):
    for i in range(n): s.path(f'M{x+4*i} {y} v{-7-(i%3)*3}',c,1.3)

def header(s,title,sub,section=None):
    s.txt(46,48,section or 'Fourier MVM multiplier',15,IDLER,650)
    s.txt(44,94,title,39,INK,700)
    s.txt(46,126,sub,19,MUTED)
    s.path(f'M46 149 H{s.w-46}',EDGE,1.3)

def key(s,y):
    x=48
    for c,label,width in [(NATIVE,'Native comb · ~1540 nm',248),(PUMP,'Pump · ~860 nm',203),(IDLER,'Sum-frequency idler · ~552 nm',312),(BUS,'Shared nonlinear guide',248)]:
        rail(s,x,y-4,x+31,y-4,c)
        s.txt(x+41,y,label,14,MUTED)
        x+=width
    s.txt(s.w-47,y,'Waveguide lengths and comb strokes are schematic.',13,MUTED,400,'end')

def captions(s,y,cols):
    s.path(f'M46 {y-20} H{s.w-46}',EDGE,1.2)
    for x,head,lines in cols:
        s.txt(x,y+8,head,18,INK,650)
        for i,line in enumerate(lines): s.txt(x,y+34+21*i,line,15,MUTED)

def sfg_sheet():
    s=Sheet(1640,1020,'Fourier MVM multiplier — one SFG branch',
            'Full optical connections of a single SFG branch, including a tapped and coherently recombined eight-packet weight reservoir, independently gated native and raw idler feedback paths, a periodically poled guide and phase-registered output.')
    header(s,'Tapped weight storage and SFG compute loop',
           'One physical SFG branch b of eight. Each guide uses masks M[8b] through M[8b + 7] on eight visits to the same vector.',
           'Fourier MVM multiplier  /  SFG branch')
    # The common reservoir includes the full selected arm and all other components.
    route(s,[(1280,270),(1460,270),(1460,192),(112,192),(112,270),(180,270)],PUMP,15)
    s.rect(706,165,119,36,'white')
    spiral(s,704,192,125,PUMP,14)
    arrow(s,646,192,PUMP,-1)
    s.label(848,182,'1 ns between successive reads of the same mask',size=16)
    s.label(49,328,'Mask input')
    rail(s,54,298,180,298,PUMP); comb(s,57,296,PUMP)
    gate(s,180,284,PUMP,82,14)
    rail(s,262,270,344,270,PUMP);rail(s,262,298,281,298,PUMP);dump(s,281,298)
    s.label(222,328,'Load / hold',anchor='middle')
    rail(s,326,298,344,298,PUMP);dump(s,326,298,side=-1)
    coupler(s,344,284,PUMP,73,14)
    s.label(379,239,'25:75 tap',anchor='middle')
    rail(s,417,270,1207,270,PUMP)
    amp(s,623,270,45,16);phase(s,790,270,56);spiral(s,930,270,75,PUMP,9)
    s.label(470,256,'75% bypass')
    s.label(648,221,'Pump gain',anchor='middle')
    s.label(819,220,'Slot phase trim',anchor='middle')
    s.txt(970,245,'Matched delay',14,MUTED,400,'middle')
    route(s,[(417,298),(520,298),(520,405),(630,405)],PUMP,16)
    arrow(s,529,405,PUMP)
    s.label(452,347,'25% work',anchor='end')
    route(s,[(984,405),(1160,405),(1160,298),(1207,298)],PUMP,14)
    filter_(s,1022,405,59,PUMP)
    s.label(1064,357,'Pump-mode filter',anchor='middle');s.txt(1064,378,'127 teeth',14,MUTED,400,'middle')
    coupler(s,1207,284,PUMP,73,14)
    rail(s,1280,298,1362,298,PUMP);dump(s,1362,298)
    s.label(1245,237,'Matched return coupler',anchor='middle')
    s.txt(1377,305,'Dark port',14,MUTED)
    s.txt(1190,364,'The filtered work arm rejoins the bypass.',14,MUTED)
    # Feed data and the raw idler through each gate into independent triplexer ports.
    route(s,[(1160,452),(1600,452),(1600,680),(171,680),(171,480),(228,480)],NATIVE,15)
    arrow(s,980,680,NATIVE,-1)
    route(s,[(1321,566),(1363,566),(1363,610),(412,610),(412,524),(437,524)],IDLER,14)
    arrow(s,900,610,IDLER,-1)
    rail(s,48,452,228,452,NATIVE)
    gate(s,228,466,NATIVE,86,14)
    rail(s,314,452,630,452,NATIVE);rail(s,314,480,332,480,NATIVE);dump(s,332,480)
    s.label(48,421,'Native input x')
    s.txt(65,484,'From 1:8 tree',14,MUTED)
    s.label(268,423,'Native add',anchor='middle')
    rail(s,418,552,437,552,IDLER);dump(s,418,552,side=-1)
    gate(s,437,538,IDLER,80,14)
    route(s,[(517,524),(580,524),(580,499),(630,499)],IDLER,10)
    rail(s,517,552,536,552,IDLER);dump(s,536,552)
    s.txt(496,583,'Idler add / clear',15,INK,650,'middle')
    wdm(s,630,452,74,47)
    rail(s,704,452,910,452,BUS);grating(s,735,452,145,'SFG')
    wdm(s,910,452,74,47,True)
    s.label(662,388,'WDM in',anchor='middle');s.label(940,388,'WDM out',anchor='middle')
    s.label(807,414,'Poled SFG · χ²',anchor='middle')
    arrow(s,724,452,BUS)
    rail(s,984,452,1079,452,NATIVE);gate(s,1079,466,NATIVE,81,14)
    rail(s,1061,480,1079,480,NATIVE);dump(s,1061,480,side=-1)
    rail(s,1160,480,1195,480,NATIVE);dump(s,1195,480)
    s.txt(1220,443,'Native return / dump',15,INK,650)
    route(s,[(984,499),(1140,499),(1140,538),(1238,538)],IDLER)
    gate(s,1238,552,IDLER,83,14)
    rail(s,1218,566,1238,566,IDLER);dump(s,1218,566,side=-1)
    rail(s,1321,538,1554,538,IDLER);cyclic(s,1364,538,58,13);phase(s,1442,538,33);arrow(s,1554,538,IDLER)
    s.label(1249,511,'Idler drop',anchor='middle')
    s.label(1463,578,'Cyclic register','+ carrier trim',anchor='middle',size=15)
    s.txt(1566,520,'To 8:1 tree',15,INK,650,'end')
    spiral(s,680,610,112,IDLER,14);spiral(s,680,680,112,NATIVE,14)
    s.txt(827,634,'Raw idler advances by 0.625 ps per lap',16,IDLER,650)
    s.txt(827,706,'Native data round trip 352.94 ps',16,NATIVE,650)
    captions(s,754,[(48,'Weight memory',['One common loop carries eight distinct masks in time.', 'The load switch selects a new mask or its stored return.']),
                      (605,'Coherent recovery',['Both pump arms arrive in the same optical mode.', 'A calibrated gain and phase are applied for each slot.']),
                      (1160,'Signal routing',['Returns feed visits 2–8. Visit 8 releases the raw idler.', 'Vacant slots clear residual fields at the gate dumps.'])])
    s.path('M46 852 H1594',EDGE,1.2)
    s.label(48,886,'Weight packets in branch 0','One full 1 ns return')
    s.txt(49,934,'17 timing slots · 58.82 ps spacing',15,MUTED)
    phases={(6*j)%17:j for j in range(8)}
    for i in range(17):
        x=444+i*64
        s.rect(x,874,60,41,'#f7e9cd' if i in phases else '#f3f6f7',r=3)
        s.txt(x+30,900,('M'+str(phases[i])) if i in phases else '–',16,PUMP if i in phases else '#8699a6',650,'middle')
    s.txt(444,941,'Timed mask packets in their physical order around the loop. Empty slots leave room for clearing.',15,MUTED)
    key(s,989)
    s.end('fourier-mvm-64-layout-sfg')


def dfg_sheet():
    s=Sheet(1640,906,'Fourier MVM multiplier — five-pass DFG readout',
            'A single DFG guide and two gated signal return rails. A separate filtered pump selector switches between a short return after visits one to four and a longer refill path after visit five. Two independent tone packets alternate vectors.')
    header(s,'Five-visit DFG readout with coherent tone refill',
           'One fixed readout tone shifts 64 selected idler teeth back to the native grid. Two stored tone packets alternate odd and even vectors.',
           'Fourier MVM multiplier  /  native readout')
    # Pump path. Both returns re-enter a single timed selector before the guide.
    route(s,[(1306,281),(1505,281),(1505,189),(322,189),(322,281),(367,281)],PUMP,14)
    route(s,[(1306,309),(1426,309),(1426,242),(147,242),(147,320),(174,320)],PUMP,14)
    spiral(s,814,189,105,PUMP,11);spiral(s,815,242,105,PUMP,11)
    arrow(s,665,189,PUMP,-1);arrow(s,665,242,PUMP,-1)
    s.label(925,181,'Short path · 352.94 ps between visits')
    s.label(925,233,'Hold path · 588.24 ps from visit 5 to vector n + 2')
    s.label(48,298,'Read tone','Phase-locked')
    rail(s,52,344,174,344,PUMP);comb(s,65,343,PUMP,1)
    coupler(s,174,332,PUMP,69,12)
    rail(s,243,344,274,344,PUMP);dump(s,274,344)
    route(s,[(243,320),(278,320),(278,309),(367,309)],PUMP)
    phase(s,289,309,38)
    s.txt(195,375,'Refill coupler + phase trim',15,INK,650,'middle')
    gate(s,367,295,PUMP,88,14)
    rail(s,455,309,475,309,PUMP);dump(s,475,309)
    route(s,[(455,281),(536,281),(536,406),(630,406)],PUMP,15)
    s.txt(409,259,'Pump select',15,INK,650,'middle')
    route(s,[(984,406),(1161,406),(1161,281),(1218,281)],PUMP,14)
    filter_(s,1030,406,58,PUMP)
    s.txt(1056,378,'Tone filter',16,INK,650,'middle')
    rail(s,1199,309,1218,309,PUMP);dump(s,1199,309,side=-1)
    gate(s,1218,295,PUMP,88,14)
    s.txt(1270,343,'Short / hold switch',16,INK,650,'middle')
    # Return of both vector fields along independent, synchronized guide paths.
    route(s,[(1132,453),(1600,453),(1600,673),(166,673),(166,481),(227,481)],IDLER,15)
    route(s,[(1318,571),(1363,571),(1363,611),(410,611),(410,526),(440,526)],NATIVE,14)
    arrow(s,910,673,IDLER,-1);arrow(s,910,611,NATIVE,-1)
    rail(s,48,453,227,453,IDLER)
    gate(s,227,467,IDLER,83,14)
    rail(s,310,453,630,453,IDLER);rail(s,310,481,330,481,IDLER);dump(s,330,481)
    s.label(47,418,'Selected idler');s.txt(64,492,'64 teeth',14,MUTED)
    s.label(269,424,'Idler add',anchor='middle')
    rail(s,419,554,440,554,NATIVE);dump(s,419,554,side=-1)
    gate(s,440,540,NATIVE,80,14)
    route(s,[(520,526),(579,526),(579,500),(630,500)],NATIVE)
    rail(s,520,554,539,554,NATIVE);dump(s,539,554)
    s.txt(498,580,'Native add / clear',15,INK,650,'middle')
    wdm(s,630,453,74,47,colors=(PUMP,IDLER,NATIVE));rail(s,704,453,910,453,BUS)
    grating(s,735,453,145,'DFG');wdm(s,910,453,74,47,True,(PUMP,IDLER,NATIVE))
    s.label(665,385,'WDM in',anchor='middle');s.label(945,385,'WDM out',anchor='middle')
    s.label(805,412,'Poled DFG · χ²',anchor='middle')
    rail(s,984,453,1051,453,IDLER);gate(s,1051,467,IDLER,81,14)
    rail(s,1032,481,1051,481,IDLER);dump(s,1032,481,side=-1)
    rail(s,1132,481,1160,481,IDLER);dump(s,1160,481)
    s.txt(1210,443,'Idler return / dump',15,INK,650)
    route(s,[(984,500),(1140,500),(1140,543),(1235,543)],NATIVE)
    gate(s,1235,557,NATIVE,83,14)
    rail(s,1214,571,1235,571,NATIVE);dump(s,1214,571,side=-1)
    rail(s,1318,543,1585,543,NATIVE);amp(s,1408,543,44,15);arrow(s,1585,543,NATIVE)
    s.txt(1263,519,'Native drop',15,INK,650,'middle')
    s.txt(1432,514,'Output gain',15,INK,650,'middle')
    comb(s,1526,543,NATIVE,11);s.txt(1574,582,'Native y = Wx',16,INK,650,'end')
    spiral(s,687,611,113,NATIVE,14);spiral(s,687,673,113,IDLER,14)
    s.txt(815,639,'Native field builds over visits 1–5',16,NATIVE,650)
    s.txt(815,701,'Unconverted idler returns for visits 2–5',16,IDLER,650)
    captions(s,751,[(48,'Visits 1–4',['The native field, remaining idler and filtered tone return', 'to the same DFG guide for the next conversion.']),
                    (607,'Visit 5',['A gate releases the native vector to its optical amplifier.', 'The idler goes to a dump. The tone takes the hold path.']),
                    (1160,'Interleaved readout',['A new vector starts every 1 ns. A single tone packet', 'serves every other vector, with a 2 ns reuse period.'])])
    key(s,879)
    s.end('fourier-mvm-64-layout-dfg')

def fan(s,ports,c,x0,x1,x2,x3,reverse=False):
    """Seven 3 dB couplers with the unused fourth port terminated at each node."""
    cols=[x0,x1,x2,x3];half=3.7; w=21
    def tr(x): return x0+x3-x if reverse else x
    def connect(ax,ay,bx,by):
        m=(ax+bx)/2
        s.core(f'M{tr(ax)} {ay} C{tr(m)} {ay} {tr(m)} {by} {tr(bx)} {by}',c,.92)
    def branch(group,depth):
        avg=sum(group)/len(group)
        if depth==3: return
        x=cols[depth]; y=avg+half; k=len(group)//2
        coupler(s,min(tr(x),tr(x+w)),y,c,w,half)
        rail(s,tr(x-9),avg+2*half,tr(x),avg+2*half,c,.72)
        dump(s,tr(x-9),avg+2*half,side=1 if reverse else -1)
        for g,out_y in [(group[:k],avg),(group[k:],avg+2*half)]:
            end=cols[depth+1];mid=sum(g)/len(g)
            connect(x+w,out_y,end,mid)
            branch(g,depth+1)
    branch(ports,0)

def mini_lane(s,y,b):
    # Branch-level optical nets, expanded in the separate full SFG drawing.
    for end,c,dy in [(831,NATIVE,28),(852,IDLER,20)]:
        sx=640 if c==NATIVE else 655
        route(s,[(end,y),(end,y+dy),(sx,y+dy),(sx,y+5)],c,7,.72)
    rail(s,475,y,651,y,NATIVE,.9)
    s.core(f'M651 {y} H677',NATIVE,.85)
    s.core(f'M660 {y+7} Q670 {y+7} 675 {y+2} H680',IDLER,.72)
    # A separated reservoir loop per lane, with a bypass around the SFG.
    route(s,[(866,y-22),(894,y-22),(894,y-37),(559,y-37),(559,y-22),(588,y-22)],PUMP,5,.68)
    rail(s,495,y-22,588,y-22,PUMP,.72)
    s.rect(550,y-25,8,6,'#c79572',r=1)  # seed / hold switch location
    coupler(s,588,y-17,PUMP,23,5)
    rail(s,611,y-22,843,y-22,PUMP,.72);amp(s,707,y-22,16,6);phase(s,760,y-22,19)
    route(s,[(611,y-12),(638,y-12),(638,y-5),(668,y-5),(676,y-1)],PUMP,4,.72)
    s.core(f'M676 {y} H803',BUS,.9);grating(s,696,y,70,'SFG',.64)
    route(s,[(799,y-1),(807,y-5),(823,y-5),(823,y-12),(843,y-12)],PUMP,4,.72)
    coupler(s,843,y-17,PUMP,23,5)
    rail(s,866,y-12,877,y-12,PUMP,.64);dump(s,877,y-12)
    rail(s,801,y,962,y,IDLER,.88)
    cyclic(s,895,y,25,7);phase(s,926,y,15)
    s.txt(489,y-29,f'M{8*b}–{8*b+7}',12,PUMP,600)
    s.txt(731,y+5,f'{b}',12,'#214c40',700,'middle')
    arrow(s,952,y,IDLER,sz=4)

def system_sheet():
    s=Sheet(1640,1084,'64 × 64 Fourier MVM multiplier — complete optical circuit',
            'A comb guard and balanced input tree feed eight parallel, timed SFG lanes. Each has one poled guide and a tapped 1 ns reservoir containing eight weight masks. Phase-registered raw idlers combine in a balanced 8 to 1 tree. A bandpass selects the middle 64 teeth. A five-visit DFG stage at fixed pump frequency returns the result to the native optical port.')
    header(s,'64 × 64 Fourier MVM multiplier',
           'A full comb passes through each SFG branch. Weight masks circulate locally, and the output leaves on the same carriers as the input.',
           'Photonic circuit  /  full stage')
    ys=[259+82*i for i in range(8)]; mid=sum(ys)/8
    s.label(63,198,'1:8 input fan-out','7 balanced couplers')
    s.label(505,187,'Eight tapped SFG branches','M labels mark eight independent 127-tooth seed inputs.')
    s.label(985,198,'8:1 idler sum','7 balanced couplers')
    s.label(1300,198,'Native readout','1 DFG guide · 5 visits')
    for y,b in zip(ys,range(8)): mini_lane(s,y,b)
    fan(s,ys,NATIVE,219,307,394,475)
    fan(s,ys,IDLER,962,1033,1105,1178,True)
    rail(s,48,mid,100,mid,NATIVE);rail(s,130,mid,219,mid,NATIVE);comb(s,51,mid-1,NATIVE,11)
    # Shared guard tap duplicates the leading 4.375 ps at the end of the packet.
    route(s,[(130,mid+8),(138,mid+8),(138,mid+26),(174,mid+26),(174,mid)],NATIVE,5,.8)
    gate(s,100,mid+4,NATIVE,30,4)
    rail(s,90,mid+8,100,mid+8,NATIVE,.58);dump(s,90,mid+8,side=-1)
    s.txt(47,mid-42,'Native x',18,INK,650)
    s.txt(47,mid-21,'64 teeth · 25 GHz',14,MUTED)
    s.txt(143,mid+52,'Guard tap',14,INK,650,'middle')
    s.txt(143,mid+71,'4.375 ps tap · 40 ps arm',13,MUTED,400,'middle')
    # Hand-off from the sum port, spectral selection, wavelength conversion and gain.
    rail(s,1178,mid,1347,mid,IDLER);filter_(s,1196,mid,49,IDLER)
    s.label(1195,mid-97,'Idler filter','190 → 64 teeth','middle')
    route(s,[(1465,mid),(1472,mid),(1472,mid+61),(1315,mid+61),(1315,mid),(1346,mid)],IDLER,9,.8)
    route(s,[(1455,mid),(1455,mid+38),(1334,mid+38),(1334,mid),(1346,mid)],NATIVE,8,.8)
    route(s,[(1448,mid-4),(1454,mid-4),(1454,mid-34),(1325,mid-34),(1325,mid-5),(1351,mid-5)],PUMP,7,.8)
    rail(s,1264,mid-34,1325,mid-34,PUMP,.8)
    s.txt(1301,mid-60,'Read tone',14,PUMP,650,'middle')
    rail(s,1345,mid,1463,mid,BUS);grating(s,1360,mid,68,'DFG',.9)
    rail(s,1461,mid,1595,mid,NATIVE);amp(s,1491,mid,33,13);comb(s,1540,mid-1,NATIVE,10);arrow(s,1595,mid,NATIVE)
    s.txt(1393,mid-70,'DFG',18,'#715889',650,'middle')
    s.txt(1559,mid-42,'Native y = Wx',17,INK,650,'middle')
    s.txt(1559,mid-20,'64 teeth · 25 GHz',14,MUTED,400,'middle')
    s.txt(1494,mid+85,'Output amplifier',14,MUTED,400,'middle')
    s.txt(656,903,'A cyclic register and carrier trim align each branch. Adjacent branches differ by a 5 ps ramp.',15,MUTED,400,'middle')
    captions(s,947,[(48,'Optical ports',['Blue input and output use the same 40 ps packet window.', 'One fresh vector enters every 1 ns at the modeled operating point.']),
                    (628,'Repeated hardware',['Each SFG has a 25% work tap and a 75% amplified bypass.', 'The detail sheet shows its switches, filters and full return paths.']),
                    (1197,'Useful work',['64 SFG encounters and 5 DFG encounters per vector.', 'Each completed vector represents 4,096 real MACs.'])])
    key(s,1060)
    s.end('fourier-mvm-64-layout')


if __name__ == '__main__':
    system_sheet()
    sfg_sheet()
    dfg_sheet()
