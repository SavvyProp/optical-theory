/* Exhaustive conditional junctions on a chip with one full idler ring.
 * Every possible perfect matching C is tried. S = I C and I(s) = s + 1.
 * Keep designs with complete spatial coverage in B visits. Also enumerate
 * exactly which source/accumulator pairs are missing for near-complete layouts.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#define MAX_B 20
static int B,partner[MAX_B],matches[MAX_B+1],minlen_counts[MAX_B+1];
static long tried,exact,candidates;
static int caps[MAX_B+1][MAX_B+1];
static void test(void){
    int S[MAX_B],seenS=0,Lmin=B,Lmax=0,chord=0,maxchord=0,distinct=B,full=0;
    for(int a=0;a<B;++a){
        S[a]=(partner[a]+1)%B;
        int d=abs(a-partner[a]);d=d<(B-d)?d:B-d;
        if(a<partner[a])chord+=d;
        if(d>maxchord)maxchord=d;
    }
    for(int a=0;a<B;++a){
        if(seenS&(1<<a))continue;
        int L=0,s=a;
        do{seenS|=(1<<s);s=S[s];++L;}while(s!=a);
        if(L<Lmin)Lmin=L;if(L>Lmax)Lmax=L;
    }
    for(int a=0;a<B;++a){
        int mask=0,s=a;
        for(int t=0;t<B;++t){mask|=1<<((s-t+B)%B);s=S[s];}
        int count=__builtin_popcount(mask);if(count<distinct)distinct=count;
        if(count==B)++full;
    }
    ++tried;++matches[distinct];
    if(full==B){++exact;++minlen_counts[Lmin];}
    if((full==B||distinct>=B-2)&&caps[distinct][Lmin]<12){
        ++caps[distinct][Lmin];++candidates;
        printf("{\"B\":%d,\"min_distinct_accumulators\":%d,\"all_sources_full\":%d,\"min_signal_cycle\":%d,\"max_signal_cycle\":%d,\"idler_cycle\":%d,\"chord_sum\":%d,\"max_circular_chord\":%d,\"C\":[",B,distinct,full,Lmin,Lmax,B,chord,maxchord);
        for(int a=0;a<B;++a)printf("%d%s",partner[a],a+1==B?"":",");
        puts("]}");
    }
}
static void walk(int mask){
    if(mask==(1<<B)-1){test();return;}
    int a=0;while(mask&(1<<a))++a;
    for(int b=a+1;b<B;++b)if(!(mask&(1<<b))){partner[a]=b;partner[b]=a;walk(mask|(1<<a)|(1<<b));}
}
int main(int ac,char**av){
    B=ac>1?atoi(av[1]):8;if(B<2||B>18||B%2)return 1;walk(0);
    fprintf(stderr,"B=%d tried=%ld exact=%ld candidates=%ld min_signal_cycles:",B,tried,exact,candidates);
    for(int a=1;a<=B;++a)if(minlen_counts[a])fprintf(stderr," %d:%d",a,minlen_counts[a]);
    fprintf(stderr," min_coverage_hist:");for(int a=1;a<=B;++a)if(matches[a])fprintf(stderr," %d:%d",a,matches[a]);fprintf(stderr,"\n");
    return 0;
}
