"""Geometry-based block placement of one 64x64 stage at its prepared ports.

Primitive devices have the nominal archived site areas. A floorplanning study,
not a detailed waveguide/electrode router. Dimensions and distances are in mm.
The placement entry point is run.py.
"""
import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'geometry'))
from delays import double_spiral

C=.299792458
NATIVE_MM_PS=C/2.2
LETTERS='ABCD'


@dataclass(frozen=True)
class Site:
    name: str
    kind: str
    w: float
    h: float
    tag: str=''


@dataclass(frozen=True)
class Box:
    site: Site
    x: float
    y: float


def overlap(a,b):
    return (min(a.x+a.site.w,b.x+b.site.w)-max(a.x,b.x)>1.e-8 and
            min(a.y+a.site.h,b.y+b.site.h)-max(a.y,b.y)>1.e-8)


def pack(seq,width,gap):
    """Bottom-left placement; search x positions at both sides of existing sites."""
    placed=[]
    for site in seq:
        candidates={0.,width-site.w}
        for b in placed:
            candidates.update((b.x+b.site.w+gap,b.x-site.w-gap))
        best=None
        for x in candidates:
            if x < -1.e-8 or x+site.w>width+1.e-8:continue
            y=0.
            for b in sorted(placed,key=lambda b:b.y):
                if x<b.x+b.site.w+gap-1.e-8 and x+site.w+gap>b.x+1.e-8 and y+site.h+gap>b.y+1.e-8:
                    y=max(y,b.y+b.site.h+gap)
            if best is None or (y,x)<best:best=y,x
        if best is None:return None
        placed.append(Box(site,best[1],best[0]))
    w=max(b.x+b.site.w for b in placed)
    h=max(b.y+b.site.h for b in placed)
    return w,h,placed


def packing_orders(parts):
    return [sorted(parts,key=key,reverse=True) for key in
            (lambda s:(s.h,s.w),lambda s:(s.w,s.h),lambda s:(s.w*s.h,s.h),lambda s:(max(s.w,s.h),s.w*s.h))]


def choose(parts,widths,gap,edge):
    best=None
    for seq in packing_orders(parts):
        for w in widths:
            sol=pack(seq,w,gap)
            if sol is None:continue
            ew,eh=sol[0]+2*edge,sol[1]+2*edge
            key=(ew*eh,max(ew,eh)/min(ew,eh))
            if best is None or key<best[0]:
                best=key,(ew,eh,[Box(b.site,b.x+edge,b.y+edge) for b in sol[2]])
    if best is None:raise ValueError('No valid footprint')
    return best[1]


@lru_cache(None)
def spiral(length,num,radius,turn,pitch):
    data,_=double_spiral(length,num,pitch=pitch,radius=radius,turn_radius=turn,samples_per_turn=400)
    return data['width_mm'],data['height_mm']


def wrap_delay(name,length,tag):
    """Straight runs joined by semicircular U-bends. Both ends reach exterior."""
    options=[]
    for segments in range(1,11):
        radius=.25
        straight=(length-(segments-1)*math.pi*radius)/segments
        if straight<.1:continue
        width=straight+radius*min(segments-1,2)+.1
        height=2*radius*(segments-1)+.1
        if segments==1 and width>5.:continue
        if width>5.2:continue
        options.append((width*height,width,height))
    if length>3.:
        sw,sh=spiral(round(length,6),1,.25,.25,.015)
        options.append((sw*sh,sw,sh))
    _,w,h=min(options)
    return Site(name,'native',w,h,tag)


def macro(key,parts,gap,choices):
    minimum=max(s.w for s in parts)
    w,h,children=choose(parts,sorted({max(minimum,w) for w in choices}),gap,.045)
    return Site(key,'group',w,h),children


def cells(period=1200,exchange=False,pair=False,turn=1.,pitch=.015,gate_length=4.,
           local_gap=.045,storage=True,gate_width=.25,static_input=False,feedback_register=False,tight_register=False,credit_core=False):
    lap={1088:320.,1200:1000./3}[period]
    # Archive-equivalent 12 mm at ng=2.2 in the pump clock. All external pump
    # feeders beyond the assumed 3-mm accessory group budget shorten the storage
    # spiral at layout extraction. Full remaining allowance is reserved here.
    pump=(period*C-(5+gate_length+3)*2.2)/1.47
    gate_count=1 if exchange else 2
    # 0.5 mm each dichroic and 0.4 mm each mode router, on both ends.
    device_access=2*(.5+.4)
    data=lap*NATIVE_MM_PS-5-gate_length*gate_count-device_access
    idler=data-.625*NATIVE_MM_PS
    parts=[]
    groups={}
    def new(name,kind,w,h,tag=''):return Site(name,kind,w,h,tag)
    def gate(name,t):return new(name,'gate',gate_length,gate_width,t)
    def add_group(key,parts_,widths):
        site,inn=macro(key,parts_,local_gap,widths)
        groups[key]=inn;parts.append(site)
    widths=[5.+i*.25 for i in range(6)]
    def dual_path(key,first,second,t,short_length,axis=.70,port=.05):
        # Antiparallel switches. The upper and lower output ports are 50 um
        # apart, the switch axes are 0.70 mm apart. Two nested U paths connect
        # the right-hand facets with a known 40 ps length difference.
        short_r,long_r=(axis-port)/2,(axis+port)/2
        short_run=(short_length-math.pi*short_r)/2
        assert short_run>0
        long_run=short_run+(40*NATIVE_MM_PS-math.pi*(long_r-short_r))/2
        right=long_run+long_r+.05
        height=axis+gate_width+.10
        parts.append(new(key,'group',gate_length+right+.1,height,t))
        groups[key]=[Box(gate(first,t),.05,.05),Box(gate(second,t),.05,axis+.05),
                     Box(new(key+' arms','native',right,axis+port+.05,t),gate_length+.05,.05+(gate_width-port-.05)/2),
                     Box(new('Arm phase trim','other',.3,.2,t),.35,.05+gate_width+.015)]
    for j,t in enumerate(LETTERS):
        inner=[new('PPLN '+t,'guide',5,.25,t)]
        labels=['S EX','I EX'] if exchange else ['S IN','S OUT','I IN','I OUT']
        for label in labels+(['P FLUSH'] if storage else []):inner.append(gate(label,t))
        for label in ('WDM IN','WDM OUT'):
            inner.append(new(label,'router',.5,.70,t))
        for label in ('MODE IN','MODE OUT'):
            inner.append(new(label,'router',.4,.875,t))
        if storage:
            inner.extend([new('P filter','filter',1.,.75,t),new('P write','other',.25,.14,t), new('P trim','other',.3,.2,t)])
        inner.append(new('phase trim','other',.3,.2,t))
        add_group('Core '+t,inner,widths)
        # A ray between known device ports is the shortest possible connection.
        # Both lanes incur at least the smaller of their two minima. A quarter-
        # mm round-down keeps this credit conservative before detailed routing.
        from access import core_options
        minimum=min(v[0] for lane in ('S','I') for v in core_options(groups['Core '+t],t,lane,exchange,euclidean=True))
        credit=math.floor(minimum*4)/4 if credit_core else 0.
        if pair:
            w,h=spiral(round(idler-1.-credit,6),2,.25,.25,.015)
            key='Native pair '+t
            parts.append(new(key,'group',w+1.1,h+.18,t))
            groups[key]=[Box(new('S/I '+t,'native',w,h,t),1.1,0),
                         Box(new('Slip '+t,'native',1.1,.32,t),0,h-.24)]
        else:
            for n,L in [('S',data),('I',idler)]:
                w,h=spiral(round(L-credit,6),1,.25,.25,.015)
                parts.append(new(n+' '+t,'native',w,h,t))
        if static_input:
            static_ps=30.-10*j
            if static_ps:parts.append(wrap_delay('Input delay '+t,static_ps*NATIVE_MM_PS,t))
        elif feedback_register:
            reg_gate=1.90
            reg_radius=(40*NATIVE_MM_PS-2*reg_gate)/(2*math.pi)
            assert reg_radius>=.25
            if j:
                width=reg_gate+2*reg_radius+.1
                height=2*reg_radius+.225
                key='Wrap '+t
                parts.append(new(key,'group',width,height,t))
                # Passive U-turns straddle the active cell. Charge the optical
                # rectangle as a composite and count its single gate by metadata.
                groups[key]=[Box(new('Feedback register '+t,'register',width,height,t),0,0)]
            align=(30.-10*j)*NATIVE_MM_PS+(reg_gate if j==0 else 0.)
            if align:parts.append(wrap_delay('Align '+t,align,t))
        elif j==0:
            # Match two 4 mm (or swept length) electrodes traversed by each active register.
            parts.append(wrap_delay('Bypass A',(36 if tight_register else 40)*NATIVE_MM_PS+2*gate_length,t))
        else:
            short=((36. if tight_register else 40.)-10*j)*NATIVE_MM_PS
            dual_path('Wrap '+t,'Wrap split','Wrap merge',t,short,*( (.515,.015) if tight_register else (.70,.05) ))
    dual_path('Input guard','Guard tap','Guard merge','',.3+math.pi*.325)
    if static_input:
        # Passive packet duplication, followed by the timed merger. Both arm
        # outputs leave the common WDM-facing end of the input block.
        g=groups['Input guard']
        g[0]=Box(new('Copy splitter','other',.30,(.60/7)/.30),.05+gate_length-.30,.032)
        g[1]=Box(gate('Copy splice',''),g[1].x,g[1].y)
    out=[gate('Shutter',''),new('SOA','io',1.,.75),new('Native filter','filter',1.,.75),
         new('Mode restore','router',.4,.875)]
    add_group('Output',out,[gate_length+i*.25 for i in range(5)])
    other=[new(name+' '+str(i+1),'other',.30,(.60/7)/.30) for name in ('Split','Sum') for i in range(3)]
    other.append(new('Taps/dumps','io',1.5,1.))
    add_group('Trees + taps',other,[1.5+i*.20 for i in range(9)])
    wp,hp=spiral(round(pump,6),4,1.,turn,pitch) if storage else (0.,0.)
    parts.append(new('Pump bank','pump',wp,hp))
    return parts,groups,dict(pump_allowance_mm=pump if storage else 0.,core_connector_credit_mm=credit,data_allowance_mm=data,idler_allowance_mm=idler,
                             period_ps=period,lap_ps=lap,gate_length_mm=gate_length,gate_width_mm=gate_width,paired_native=pair,
                             exchange=exchange,pump_local_radius_mm=turn,pump_pitch_mm=pitch,storage=storage,static_input=static_input,feedback_register=feedback_register,tight_register=tight_register)
