"""Draw the packet-preserving branch phase register using the circuit plate symbols."""
import argparse

from draw_fourier64 import (DEST, Sheet, header, route, rail, arrow, gate, phase, spiral,
                            dump, IDLER, INK, MUTED, EDGE)


def draw():
    s = Sheet(1430, 820, 'Fourier MVM multiplier — cyclic branch register',
              'A timed optical switch sends the head of a 40 ps idler packet down the '
              'long arm and the tail down the short arm. A second switch places both '
              'segments in one common output window. Two timing traces show the rotation.')
    header(s, 'Keeping all eight branch outputs in the same time slot',
           'One cyclic register per SFG branch, after release and before the coherent combiner.',
           'Fourier MVM multiplier  /  branch phase register')
    s.label(48, 206, 'Raw idler', 'from final SFG visit')
    rail(s, 48, 317, 260, 317, IDLER)
    arrow(s, 203, 317, IDLER)
    gate(s, 260, 330, IDLER, 125, 13)
    rail(s, 225, 343, 260, 343, IDLER)
    dump(s, 220, 343, IDLER, -1)
    s.label(221, 416, 'EO time demultiplexer', 'Switch at input time 40 − s.')
    route(s, [(385,317),(425,317),(425,248),(500,248)], IDLER)
    spiral(s, 500, 248, 290, IDLER, 25)
    route(s, [(790,248),(875,248),(875,317),(913,317)], IDLER)
    s.label(630, 192, 'Head takes the long arm', 'Delay = s + 40 ps', 'middle')
    route(s, [(385,343),(425,343),(425,375),(875,375),(875,343),(913,343)], IDLER)
    phase(s, 680, 375, 55)
    s.label(646, 421, 'Tail takes the short arm', 'Delay = s plus a carrier phase trim.', 'middle')
    gate(s, 913, 330, IDLER, 125, 13)
    rail(s, 1038,317,1350,317,IDLER)
    phase(s, 1114,317,54)
    arrow(s, 1320,317,IDLER)
    rail(s, 1038,343,1070,343,IDLER)
    dump(s,1070,343,IDLER)
    s.label(896, 416, 'EO time multiplexer', 'Switch at output time s.')
    s.label(1180, 244, 'Registered idler', 'to the 8:1 field combiner')
    s.path('M48 467 H1380',EDGE,1.2)
    s.txt(48,506,'Example timing for masks 24–31',23,INK,680)
    s.txt(48,533,'Branch 3 uses a 19.375 ps rotation. Both arms share the same input and output switches.',17,MUTED)
    x0, width = 315, 870
    colors = {'Head':'#d7eee7', 'Tail':'#f0e3c9'}
    for y, title, items in [(574,'Input slot',[('Head',20.625),('Tail',19.375)]),
                            (647,'Output slot',[('Tail',19.375),('Head',20.625)])]:
        s.txt(48,y+23,title,18,INK,650)
        x = x0
        for segment, duration in items:
            w = duration*width/40
            s.rect(x,y,w,37,colors[segment],'white',2)
            s.txt(x+w/2,y+24,f'{segment}   {duration:g} ps',16,INK,600,'middle')
            x += w
        s.txt(x0-12,y+23,'0' if title=='Input slot' else '40',14,MUTED,400,'end')
        s.txt(x+12,y+23,'40 ps' if title=='Input slot' else '80 ps',14,MUTED)
    s.txt(48,746,'Each branch uses s = (8b + 7) × 0.625 ps. The two arms differ by 40 ps, about 5.45 mm at group index 2.2.',17,INK)
    s.txt(48,774,'The shortest segment in the eight registers is 0.625 ps. Finite switching edges affect the recovered matrix.',16,MUTED)
    s.end('fourier-mvm-64-layout-register')


def export_sheets():
    import cairo
    import gi
    gi.require_version('Rsvg', '2.0')
    from gi.repository import Rsvg

    page_w, page_h = 1191, 842  # A3 landscape in points
    surface = cairo.PDFSurface(str(DEST / 'fourier-mvm-64-layout.pdf'), page_w, page_h)
    surface.set_metadata(cairo.PDF_METADATA_TITLE, '64 × 64 Fourier MVM multiplier — optical layout')
    for suffix in ('', '-sfg', '-dfg', '-register'):
        svg = Rsvg.Handle.new_from_file(str(DEST / f'fourier-mvm-64-layout{suffix}.svg'))
        rect = Rsvg.Rectangle()
        rect.width, rect.height = page_w, page_h
        ctx = cairo.Context(surface)
        ctx.set_source_rgb(1, 1, 1)
        ctx.paint()
        svg.render_document(ctx, rect)
        ctx.show_page()
    surface.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdf', action='store_true', help='Also assemble all four existing SVG sheets.')
    draw()
    if parser.parse_args().pdf:
        export_sheets()
