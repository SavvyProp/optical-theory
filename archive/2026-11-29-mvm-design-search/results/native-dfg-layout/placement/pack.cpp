// Rectangular preliminary placement with fixed pump escape bays. Input uses mm.
// All active sites remain horizontal. Randomized order has a fixed seed.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <tuple>
#include <random>
#include <vector>
using namespace std;
struct Rect { double x,y,w,h; };
struct Item { double w,h; int group,role; };
const double eps=1e-8;
bool contains(Rect a,Rect b) {
    return b.x>=a.x-eps && b.y>=a.y-eps && b.x+b.w<=a.x+a.w+eps && b.y+b.h<=a.y+a.h+eps;
}
void reserve(vector<Rect>& spaces, Rect r) {
    vector<Rect> tmp;
    for(auto s:spaces) {
        double R=s.x+s.w, T=s.y+s.h;
        if(r.x>=R-eps || r.x+r.w<=s.x+eps || r.y>=T-eps || r.y+r.h<=s.y+eps) {tmp.push_back(s);continue;}
        if(r.x>s.x+eps) tmp.push_back({s.x,s.y,r.x-s.x,s.h});
        if(r.x+r.w<R-eps) tmp.push_back({r.x+r.w,s.y,R-r.x-r.w,s.h});
        if(r.y>s.y+eps) tmp.push_back({s.x,s.y,s.w,r.y-s.y});
        if(r.y+r.h<T-eps) tmp.push_back({s.x,r.y+r.h,s.w,T-r.y-r.h});
    }
    spaces.clear();
    for(int i=0;i<(int)tmp.size();++i) {
        bool enclosed=false;
        for(int j=0;j<(int)tmp.size();++j) if(i!=j && contains(tmp[j],tmp[i]) &&
            (!contains(tmp[i],tmp[j]) || j<i)) {enclosed=true;break;}
        if(!enclosed) spaces.push_back(tmp[i]);
    }
}
struct Net {
    int core,coil;
    double limit,ax,ay,bx,by;
    std::vector<std::vector<double>> options;
};
double wire(const Net& net,Rect core,Rect coil){
    double x=coil.x-core.x,y=coil.y-core.y,access=1e20;
    for(auto const& q:net.options){
        double ab=abs(q[1]-x-net.ax)+abs(q[2]-y-net.ay)+abs(q[3]-x-net.bx)+abs(q[4]-y-net.by);
        double ba=abs(q[1]-x-net.bx)+abs(q[2]-y-net.by)+abs(q[3]-x-net.ax)+abs(q[4]-y-net.ay);
        access=min(access,q[0]+min(ab,ba));
    }
    return access;
}
int main(){
    int n,trials,layer;double gap,edge,pw,ph,bay,local_limit;
    if(!(cin>>n>>trials>>gap>>edge>>pw>>ph>>bay>>local_limit>>layer))return 1;
    vector<Item> site(n);
    for(auto& v:site)cin>>v.w>>v.h>>v.group>>v.role;
    int nn;cin>>nn;vector<Net> nets(nn);
    for(auto& net:nets) {
        int no;cin>>net.core>>net.coil>>net.limit>>net.ax>>net.ay>>net.bx>>net.by>>no;
        for(int k=0;k<no;++k){vector<double> op(5);for(double& v:op)cin>>v;net.options.push_back(op);}
    }
    mt19937 rng(128336);
    uniform_real_distribution<double> u(0.,1.);
    double best=1e12,bestW=0,bestH=0;
    vector<Rect> bestp;
    for(int it=0;it<trials;++it) {
        double W=8.4+.10*(rng()%72);
        if(W<pw+2*bay)continue;
        double x=(it%3)*.5*(W-pw-2*bay),y=.1*(rng()%27);
        int obstacles=layer==1 ? 2 : pw>0 ? 3 : 0;
        vector<Rect> placed(n+obstacles);
        // left-facing bundle exits near top left, right-facing bundle near bottom right.
        if(layer==1){
            placed[n]={x,y+ph-1.15,1.95,1.15};
            placed[n+1]={x+2*bay+pw-1.95,y,1.95,1.15};
        }else if(obstacles){
        placed[n]={x+bay,y,pw,ph};
        placed[n+1]={x,y+ph-bay,bay,bay};
        placed[n+2]={x+bay+pw,y,bay,bay};
        }
        vector<Rect> free{{0,0,W+gap,28}};
        for(int i=n;i<n+obstacles;++i){auto r=placed[i];reserve(free,{r.x,r.y,r.w+gap,r.h+gap});}
        vector<pair<double,int>> order;
        double noise=.08+.75*u(rng);
        for(int i=0;i<n;++i){
            double v=(it%3==0?site[i].w:it%3==1?site[i].h:site[i].h*site[i].w);
            order.emplace_back(-v*(1.+noise*(u(rng)-.5)),i);
        }
        sort(order.begin(),order.end());
        if(it%3!=0){
            int start=rng()%4;
            stable_sort(order.begin(),order.end(),[&](auto aa,auto bb){
                auto priority=[&](int idx){
                    int g=site[idx].group;
                    return g==4?4:(g+start)%4;
                };
                return priority(aa.second)<priority(bb.second);
            });
        }
        vector<bool> ready(n,false);
        bool ok=true;double high=obstacles ? y+ph : 0.;
        vector<double> sx(5),sy(5),count(5);
        double attraction=(it%4==0?0:.08+.28*u(rng));
        for(auto [key,i]:order) {
            auto a=site[i];double v=1e20;Rect rect{};
            for(auto s:free){
                if(s.w+eps<a.w+gap || s.h+eps<a.h+gap)continue;
                double dw=s.w-a.w-gap,dh=s.h-a.h-gap;
                double xx[2]={s.x,s.x+dw},yy[2]={s.y,s.y+dh};
                for(double px:xx)for(double py:yy){
                    double cx=px+a.w/2,cy=py+a.h/2;
                    double locality=count[a.group]?abs(cx-sx[a.group]/count[a.group])+abs(cy-sy[a.group]/count[a.group]):0;
                    bool legal=true;
                    for(auto const& net:nets){
                        if(net.core!=i && net.coil!=i)continue;
                        if(net.core==i && ready[net.coil])legal &= wire(net,{px,py,a.w,a.h},placed[net.coil])<=net.limit;
                        if(net.coil==i && ready[net.core])legal &= wire(net,placed[net.core],{px,py,a.w,a.h})<=net.limit;
                    }
                    if(!legal)continue;
                    double fit=it%3==0?min(dw,dh):it%3==1?.08*(s.w*s.h-a.w*a.h):.35*dw+.025*dh;
                    double score=2.5*max(0.,py+a.h-high)+.43*py+fit+attraction*locality;
                    if(score<v){v=score;rect={px,py,a.w,a.h};}
                }
            }
            if(v>1e19){ok=false;break;}
            placed[i]=rect;ready[i]=true;high=max(high,rect.y+rect.h);
            reserve(free,{rect.x,rect.y,rect.w+gap,rect.h+gap});
            sx[a.group]+=rect.x+rect.w/2;sy[a.group]+=rect.y+rect.h/2;count[a.group]++;
        }
        if(!ok)continue;
        // An optimistic rectilinear access lower bound between native coils and
        // the WDM/guide core. Detailed port-to-port routing is a separate step.
        for(int i=0;i<n;++i) if(site[i].role==1) {
            auto core=placed[i];
            for(int j=0;j<n;++j) if(site[j].role==2 && site[i].group==site[j].group) {
                auto coil=placed[j];
                double dx=std::max({0.,core.x-coil.x-coil.w,coil.x-core.x-core.w});
                double dy=std::max({0.,core.y-coil.y-coil.h,coil.y-core.y-core.h});
                if(dx+dy>local_limit)ok=false;
            }
        }
        if(!ok)continue;
        for(const auto& net:nets) if(wire(net,placed[net.core],placed[net.coil])>net.limit)ok=false;
        if(!ok)continue;
        double width=layer==1?x+pw+2*bay:0.;for(auto p:placed)width=max(width,p.x+p.w);
        double area=(width+2*edge)*(high+2*edge);
        if(area<best){best=area;bestp=placed;bestW=width+2*edge;bestH=high+2*edge;}
    }
    if(bestp.empty())return 2;
    cout.precision(12);cout<<bestW<<" "<<bestH<<"\n";
    for(auto r:bestp)cout<<r.x+edge<<" "<<r.y+edge<<"\n";
}
