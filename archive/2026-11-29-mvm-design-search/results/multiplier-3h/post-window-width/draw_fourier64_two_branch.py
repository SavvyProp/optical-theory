"""Draw the two-branch 64 × 64 circuit with the component symbols of the eight-branch layout."""

from draw_fourier64 import (
    BUS, EDGE, IDLER, INK, MUTED, NATIVE, PUMP, Sheet, amp, arrow, comb, coupler,
    cyclic, dump, filter_, gate, grating, header, key, phase, rail, route, spiral, wdm,
)


def branch(sheet, y, name, first, shift):
    s = sheet
    title = f'Branch {name}   ·   Fourier masks {first}–{first + 31}'
    s.txt(325, y-132, title, 22, INK, 700)
    s.txt(325, y-109, '32 visits to one SFG guide', 15, MUTED)
    # Recovered pump and bypass share one optical reservoir and one write/hold gate.
    route(s, [(828,y-52),(857,y-52),(857,y-83),(414,y-83),(414,y-52),(435,y-52)], PUMP, 8)
    spiral(s, 564, y-83, 75, PUMP, 8)
    s.txt(680, y-92, '2.5 ns weight loop', 15, PUMP, 600)
    rail(s, 327,y-40,435,y-40,PUMP); comb(s,329,y-42,PUMP,8)
    gate(s,435,y-46,PUMP,34,6)
    rail(s,469,y-52,492,y-52,PUMP); coupler(s,492,y-46,PUMP,29,6)
    rail(s,521,y-52,799,y-52,PUMP); amp(s,594,y-52,22,8); phase(s,661,y-52,22)
    s.txt(544,y-61,'75% bypass · gain and phase',13,PUMP)
    route(s,[(521,y-40),(541,y-40),(541,y-20),(555,y-20)],PUMP,5)
    wdm(s,555,y,60,20); wdm(s,711,y,60,20,True)
    route(s,[(771,y-20),(789,y-20),(789,y-40),(799,y-40)],PUMP,4)
    filter_(s,762,y-20,20,PUMP)
    coupler(s,799,y-46,PUMP,29,6); rail(s,828,y-40,838,y-40,PUMP); dump(s,838,y-40)
    s.txt(496,y-17,'25% tap',13,PUMP,600,'middle')
    # Each colour gets an independently switched input and output for its recirculation.
    rail(s,312,y,484,y,NATIVE); gate(s,484,y+4,NATIVE,29,4); rail(s,513,y,555,y,NATIVE)
    rail(s,771,y,789,y,NATIVE)
    gate(s,789,y+6,NATIVE,27,6)
    route(s,[(816,y),(827,y),(827,y+72),(471,y+72),(471,y+8),(484,y+8)],NATIVE,6,.9)
    rail(s,816,y+12,820,y+12,NATIVE,.6); dump(s,820,y+12)
    route(s,[(807,y+41),(520,y+41),(520,y+20),(527,y+20)],IDLER,5,.85)
    gate(s,527,y+24,IDLER,20,4); rail(s,547,y+20,555,y+20,IDLER,.85)
    rail(s,615,y,711,y,BUS); grating(s,628,y,69,'SFG')
    s.txt(664,y-17,'SFG',15,INK,650,'middle')
    rail(s,771,y+20,807,y+20,IDLER); gate(s,807,y+24,IDLER,30,4)
    route(s,[(837,y+28),(845,y+28),(845,y+41),(807,y+41)],IDLER,5,.85)
    rail(s,837,y+20,985,y+20,IDLER)
    cyclic(s,871,y+20,40,11); phase(s,927,y+20,23); arrow(s,975,y+20,IDLER)
    s.txt(923,y-11,'Phase register',15,INK,650,'middle')
    s.txt(923,y+6,f'{shift} ps shift',13,MUTED,400,'middle')
    s.txt(637,y+62,'Raw idler return',13,IDLER,600,'middle')
    s.txt(635,y+92,'Native return  ·  idler advances by 0.625 ps per lap',13,NATIVE,600,'middle')
    arrow(s,604,y+41,IDLER,-1,5); arrow(s,604,y+72,NATIVE,-1,5)


def draw():
    s = Sheet(1640,910,'64 × 64 Fourier multiplier with two SFG branches',
              'A native comb splits between two 32-visit SFG loops. Each has a tapped '
              'weight store and a cyclic register. A coherent sum, band filter, five-visit '
              'DFG loop and amplifier deliver the output on the input carriers.')
    header(s,'64 × 64 Fourier multiplier with two SFG branches',
           'One 64-tooth input feeds both guides. Each guide applies half of the 64 Fourier masks.',
           'Optical layout  /  resident weights')
    y_a, y_b, mid = 316, 603, 460
    branch(s,y_a,'A',0,'19.375'); branch(s,y_b,'B',32,'39.375')
    # Splitter and combiner each have one terminated port.
    rail(s,48,mid,119,mid,NATIVE); comb(s,50,mid-1,NATIVE,10)
    gate(s,119,mid+5,NATIVE,33,5); rail(s,152,mid,200,mid,NATIVE)
    route(s,[(152,mid+10),(157,mid+10),(157,mid+34),(176,mid+34),(176,mid)],NATIVE,4,.8)
    coupler(s,200,mid+6,NATIVE,34,6)
    rail(s,188,mid+12,200,mid+12,NATIVE,.7); dump(s,188,mid+12,side=-1)
    route(s,[(234,mid),(259,mid),(259,y_a),(312,y_a)],NATIVE,15)
    route(s,[(234,mid+12),(259,mid+12),(259,y_b),(312,y_b)],NATIVE,15)
    s.label(49,mid-63,'Native input x','64 teeth · 25 GHz')
    s.txt(153,mid+60,'Guard tap',14,INK,600,'middle')
    s.txt(153,mid+80,'19.375 ps copy',13,MUTED,400,'middle')
    s.txt(225,mid-21,'1:2',16,NATIVE,650,'middle')
    route(s,[(985,y_a+20),(1014,y_a+20),(1014,mid),(1047,mid)],IDLER,13)
    route(s,[(985,y_b+20),(1014,y_b+20),(1014,mid+12),(1047,mid+12)],IDLER,13)
    coupler(s,1047,mid+6,IDLER,31,6); rail(s,1078,mid+12,1089,mid+12,IDLER,.7); dump(s,1089,mid+12)
    rail(s,1078,mid,1203,mid,IDLER); filter_(s,1124,mid,43,IDLER)
    s.txt(1062,mid-21,'2:1',16,IDLER,650,'middle')
    s.txt(1110,mid+43,'Coherent sum',15,INK,650,'middle')
    s.txt(1110,mid+64,'Select 64 of 190 teeth',14,MUTED,400,'middle')
    # DFG pump takes the short path between encounters and the hold path after visit five.
    s.txt(1168,220,'Shared optical readout',22,INK,700)
    s.txt(1168,247,'One DFG guide · five visits',16,MUTED)
    s.txt(1247,280,'Fixed-tone refill',14,PUMP,600)
    gate(s,1233,mid-66,PUMP,32,5); gate(s,1445,mid-66,PUMP,32,5)
    route(s,[(1477,mid-71),(1491,mid-71),(1491,mid-112),(1213,mid-112),(1213,mid-71),(1233,mid-71)],PUMP,7)
    route(s,[(1477,mid-61),(1514,mid-61),(1514,mid-148),(1343,mid-148)],PUMP,7)
    coupler(s,1306,mid-153,PUMP,37,5)
    rail(s,1343,mid-158,1390,mid-158,PUMP); arrow(s,1358,mid-158,PUMP,-1,4)
    rail(s,1298,mid-158,1306,mid-158,PUMP,.75); dump(s,1298,mid-158,side=-1)
    route(s,[(1306,mid-148),(1194,mid-148),(1194,mid-61),(1233,mid-61)],PUMP,7)
    spiral(s,1388,mid-148,48,PUMP,7); spiral(s,1367,mid-112,42,PUMP,7)
    s.txt(1418,mid-160,'Hold',13,PUMP,600,'middle'); s.txt(1386,mid-124,'Short',13,PUMP,600,'middle')
    route(s,[(1265,mid-71),(1273,mid-71),(1273,mid-32),(1282,mid-32)],PUMP,5)
    route(s,[(1428,mid-32),(1438,mid-32),(1438,mid-71),(1445,mid-71)],PUMP,5)
    filter_(s,1424,mid-32,15,PUMP)
    # Native and idler each have an add gate, a drop gate and a dedicated return.
    gate(s,1203,mid+4,IDLER,30,4); rail(s,1233,mid,1282,mid,IDLER)
    rail(s,1428,mid,1448,mid,IDLER); gate(s,1448,mid+4,IDLER,30,4)
    rail(s,1478,mid,1488,mid,IDLER,.75); dump(s,1488,mid)
    route(s,[(1478,mid+8),(1494,mid+8),(1494,mid+115),(1183,mid+115),(1183,mid+8),(1203,mid+8)],IDLER,8)
    gate(s,1230,mid+36,NATIVE,28,4); rail(s,1258,mid+32,1282,mid+32,NATIVE)
    rail(s,1428,mid+32,1468,mid+32,NATIVE); gate(s,1468,mid+36,NATIVE,28,4)
    route(s,[(1496,mid+40),(1506,mid+40),(1506,mid+75),(1217,mid+75),(1217,mid+40),(1230,mid+40)],NATIVE,8)
    wdm(s,1282,mid,61,32,colors=(PUMP,IDLER,NATIVE))
    rail(s,1343,mid,1367,mid,BUS); grating(s,1340,mid,31,'DFG')
    wdm(s,1367,mid,61,32,True,(PUMP,IDLER,NATIVE))
    s.txt(1356,mid-24,'DFG',15,INK,650,'middle')
    rail(s,1496,mid+32,1597,mid+32,NATIVE); amp(s,1514,mid+32,25,10); comb(s,1555,mid+31,NATIVE,7); arrow(s,1597,mid+32,NATIVE)
    s.label(1600,mid-47,'Native y = Wx','64 teeth · 25 GHz',anchor='end')
    s.txt(1553,mid+77,'Output gain',14,INK,600,'middle')
    s.txt(1210,mid+148,'Native and idler return separately.',14,MUTED)
    s.txt(1210,mid+169,'Six switches route signals and tone.',14,MUTED)
    s.path('M46 731 H1594',EDGE,1.2)
    for x, title, first, second in [
        (48,'Two resident weight stores','Each loop holds 32 distinct 127-tooth masks.','The 25% working arm returns its residual pump.'),
        (602,'Three nonlinear guides','64 SFG visits and five DFG visits per vector.','One completed vector gives 4,096 real MACs.'),
        (1144,'400 million vectors/s','One vector enters every 2.5 ns.','Independent vectors overlap in the loops.'),
    ]:
        s.txt(x,768,title,21,INK,650); s.txt(x,795,first,16,MUTED); s.txt(x,818,second,16,MUTED)
    key(s,877)
    s.end('fourier-mvm-64-two-branch')


if __name__ == '__main__':
    draw()
