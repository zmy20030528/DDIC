#include <algorithm>
#include <iomanip>
#include <omp.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <array>
using namespace std;
using U=uint32_t; using B=uint8_t; using Bytes=vector<B>;
constexpr int C=192,N=C*128;
constexpr int NA=11;
constexpr U H=1u<<31,Q=1u<<30;
constexpr double alpha[NA]={0, .0005, .001, .002, .005, .01, .02, .04, .08, .12, .16};
void check(bool t){if(!t)throw runtime_error("invalid input or stream");}
template<class T>vector<T> load(string name,size_t n){ifstream f(name,ios::binary);vector<T> a(n);check(bool(f.read((char*)a.data(),sizeof(T)*n)));return a;}
void save(string path,const Bytes& v){ofstream f(path,ios::binary);f.write((const char*)v.data(),v.size());f.close();check(bool(f));}
struct Interval{U a,b;};
vector<Interval> tables(const string& file,double al){auto p=load<double>(file,8*6144);vector<Interval> t;for(double v:p){check(v>0&&v<1);auto q=[](double x){return U(clamp(x*4294967296.+.5,8.,4294967288.));};U a=q(pow(1-v,1-al)),b=al?q(1-pow(v,1-al)):a;check(a>=b);t.push_back({a,b});}return t;}
// Neural bottleneck mode (full 8-bit tree) is kept but unused in these experiments.
bool neural_prior=false;
int context(int i,int k,const B* z){if(neural_prior)return (i/128)*255+(1<<(7-k))-1+(z[i]>>(k+1));int j=i%128;return k*6144+32*(i/128)+4*min(z[i]>>(k+1),7)+2*(j%16&&z[i-1])+(j>=16&&z[i-16]);}
struct State{U l=0,h=~0u;U cut(U f)const{return l+U(((uint64_t(h)-l+1)*f)>>32);} };
struct Encoder:State{
 int count=0,pending=0;Bytes data;
 void put(int b){if(!(count%8))data.push_back(0);data.back()|=b<<(7-count%8);count++;}
 void flush(int b){put(b);while(pending){put(!b);pending--;}}
 void bit(int b,Interval p){if(b)l=cut(p.b);else h=cut(p.a)-1;
  for(;;){if(h<H)flush(0);else if(l>=H){flush(1);l-=H;h-=H;}else if(l>=Q&&h<3*Q){pending++;l-=Q;h-=Q;}else break;l<<=1;h=(h<<1)|1;}}
};
Bytes encode(const B*x,const vector<Interval>& t,int profile){Encoder e;for(int j=0;j<128;j++)for(int k=7;k>=0;k--)for(int c=0;c<C;c++){int i=c*128+j;e.bit((x[i]>>k)&1,t[context(i,k,x)]);}e.pending++;e.flush(e.l>=Q);Bytes pkt={0xd3,B(profile),B(e.data.size()>>8),B(e.data.size())};check(e.data.size()<65536);pkt.reserve(4+e.data.size());for(auto byte:e.data)pkt.push_back(byte);return pkt;}
int rule=0;
struct Path:State{
 double priority=0;array<float,C> logits{};
 U code=0;int pos=64; // four header bytes plus the 32-bit initial code
 double score=0;array<B,N> z{};
 
 void renorm(const Bytes& d){for(;;){if(h<H){}else if(l>=H){l-=H;h-=H;code-=H;}else if(l>=Q&&h<3*Q){l-=Q;h-=Q;code-=Q;}else break;l<<=1;h=(h<<1)|1;code<<=1;if(size_t(pos/8)<d.size())code|=(d[pos/8]>>(7-pos%8))&1;pos++;}}
};
// r counts every renormalization, including deferred E3 events.
bool lengthOK(const Path& p,const Bytes& d){return size_t((p.pos-64+2+7)/8)==d.size()-4;}
bool stateOK(const Path& p){return p.code==(p.l<Q?Q:H);}
#include "cross.inc"
int generator;
struct Stats{double search=0,verify=0;int pruned=-1;};
struct Scores{double logq[2],inc[2];};
void decodeCity(const Bytes& d,const vector<Interval>& t,const vector<Scores>& probs,const float* base,const float* w,size_t beam,B* out,B* verified,int& matches,Stats& st,const B* truth){
 double start=omp_get_wtime();
 vector<Path> pool(2*beam);vector<int> live{0},freeids;for(size_t i=1;i<2*beam;i++)freeids.push_back(i);
 for(int i=4;i<8;i++)pool[0].code=(pool[0].code<<8)|(size_t(i)<d.size()?d[i]:0);

 for(int j=0;j<128;j++)for(int k=7;k>=0;k--){
  for(int id:live){auto& a=pool[id];copy_n(base+(j*8+k)*C,C,a.logits.begin());
   for(int l=0;l<C;l++){int v=min(a.z[l*128+j]>>(k+1),7);if(v){const auto row=w+(k*C+l)*C;for(int ch=0;ch<C;ch++)a.logits[ch]+=v*row[ch];}}}
  for(int c=0;c<C;c++){
   int i=c*128+j,m=live.size();
   for(int ix=0;ix<m;ix++){
    Path& p=pool[live[ix]];auto f=t[context(i,k,p.z.data())];U hi=p.cut(f.a),lo=p.cut(f.b);bool zero=p.code<hi,one=p.code>=lo;
    double l=p.logits[c],cost=log1p(exp(-abs(l)));int ctx=context(i,k,p.z.data());Scores v;
    v.logq[0]=-cost-max(l,0.);v.logq[1]=-cost-max(-l,0.);
    for(int bit=0;bit<2;bit++)if(bit?one:zero){double r=v.logq[bit]-probs[ctx].logq[bit];v.inc[bit]=rule==1?r:max(0.,r)+log1p(exp(-abs(r)))-log(2.);}
    if(one){Path* b=&p;if(zero){int id=freeids.back();freeids.pop_back();live.push_back(id);b=&pool[id];*b=p;}
     b->l=lo;b->z[i]|=1<<k;b->score+=v.logq[1];b->priority+=v.inc[1];b->renorm(d);}
    if(zero){p.h=hi-1;p.score+=v.logq[0];p.priority+=v.inc[0];p.renorm(d);}
   }
   if(live.size()>beam){partial_sort(live.begin(),live.begin()+beam,live.end(),[&](int a,int b){return pool[a].priority!=pool[b].priority?pool[a].priority>pool[b].priority:a<b;});
    while(live.size()>beam){freeids.push_back(live.back());live.pop_back();}}
  }
 }
 double tick=omp_get_wtime();st.search=tick-start;
 int top=live.front(),valid=-1;matches=0;
 for(int id:live){auto& x=pool[id];if(x.score>pool[top].score)top=id;
  if(lengthOK(x,d)&&stateOK(x)){matches++;if(valid<0||x.score>pool[valid].score)valid=id;}}
 st.verify=omp_get_wtime()-tick;if(truth&&generator>=0)crosscheck(pool,live,d,truth,generator,top,valid);
 if(truth){st.pruned=1;for(int id:live)if(equal(pool[id].z.begin(),pool[id].z.end(),truth))st.pruned=0;}
 copy_n(pool[top].z.data(),N,out);copy_n(pool[valid<0?top:valid].z.data(),N,verified);
}
// city23 mode pc src-or-side packetdir n profile [pn beam rule prefix]
int main(int argc,char** argv){try{
 check(argc==7||argc==11);int n=stoi(argv[5]),tag=stoi(argv[6]);check(tag>=128&&tag<176&&n>0&&n<5000);double al=tag>=172?.03:alpha[(tag-128)%11];auto t=tables(argv[2],al);string dir=argv[4];auto path=[&](int i){return dir+"/"+to_string(i)+".d3";};
   check(argc==11&&string(argv[1])=="decode");auto pc=load<double>(argv[2],49152);auto w=load<float>(string(argv[3])+".weights",8*C*C);int beam=stoi(argv[8]);rule=stoi(argv[9]);check(beam==128&&(rule==1||rule==2));vector<Scores> probs(pc.size());
  for(size_t i=0;i<pc.size();i++){probs[i].logq[0]=log1p(-pc[i]);probs[i].logq[1]=log(pc[i]);}
Bytes raw(n*N),verified(n*N);vector<int> nm(n);int bad=0;vector<Stats> stats(n);Bytes observer;observer=load<B>("city_replay22/dataC/3/x",n*N);
  generator=stoi(argv[7]);results.resize(n);if(generator>=0)audit.init(n);
  #pragma omp parallel for schedule(dynamic) reduction(+:bad)
 for(int i=0;i<n;i++){try{sample_id=i;ifstream file(path(i),ios::binary);check(bool(file));Bytes d((istreambuf_iterator<char>(file)),{});check(d.size()>4&&d[0]==0xd3&&d[1]==tag&&d.size()==4u+256*d[2]+d[3]);vector<float> base(8*N);ifstream sf(argv[3],ios::binary);sf.seekg(size_t(i)*8*N*sizeof(float));check(bool(sf.read((char*)base.data(),8*N*sizeof(float))));decodeCity(d,t,probs,base.data(),w.data(),beam,raw.data()+i*N,verified.data()+i*N,nm[i],stats[i],observer.empty()?nullptr:observer.data()+i*N);}catch(...){bad++;}}
 check(!bad);string dest=argv[10];save(dest+".raw",raw);save(dest+".verified",verified);ofstream o(dest+".counts");for(int k:nm)o<<k<<'\n';o.close();check(bool(o));ofstream timefile(dest+".stats");timefile<<setprecision(12);for(auto &v:stats)timefile<<v.search<<' '<<v.verify<<' '<<v.pruned<<'\n';timefile.close();check(bool(timefile));if(generator>=0){ofstream mat(dest+".cross");mat<<setprecision(16);for(auto &a:results){mat<<a.retained<<' '<<a.live<<' '<<a.deviation;for(auto x:a.raw)mat<<' '<<x;for(auto x:a.post)mat<<' '<<x;mat<<'\n';}mat.close();check(bool(mat));}return 0;
 }catch(const exception&e){fprintf(stderr,"%s\n",e.what());return 1;}}
