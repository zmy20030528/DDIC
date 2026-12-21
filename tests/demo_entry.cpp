// Instrument the published table codec without modifying search, ranking or ties.
#define main table_cli
#include "instrumented.cpp"
#undef main
#include <iostream>
int main(int argc,char**argv){
 check(argc==3);string mode=argv[1];int id=stoi(argv[2]);check(id>=0&&id<4);
 const int tag=172;auto cuts=tables("pc",.03);auto flat=load<U>("cuts",2*49152);
 for(int i=0;i<49152;i++)check(flat[2*i]==cuts[i].a&&flat[2*i+1]==cuts[i].b);
 if(mode=="encode"){auto x=load<B>("source",N);save("packet",encode(x.data(),cuts,tag));return 0;}
 check(mode=="decode");ifstream f("packet",ios::binary);Bytes d((istreambuf_iterator<char>(f)),{});check(d.size()>4&&d[0]==0xd3&&d[1]==tag&&d.size()==4u+256*d[2]+d[3]);auto y=load<B>("side",N);auto pc=load<double>("pc",49152);auto pn=load<double>("pn",8*49152);vector<Scores> probs(pn.size());
 for(size_t i=0;i<pn.size();i++)for(int b=0;b<2;b++){double q=b?pn[i]:1-pn[i],p=b?pc[i/8]:1-pc[i/8];probs[i].logq[b]=log(q);probs[i].inc[b]=log(q/p);}
 Bytes raw(N),post(N);int nm=0;decodeCity(d,cuts,probs,y.data(),4,raw.data(),post.data(),nm);save("raw",raw);save("verified",post);cout<<nm<<' '<<audit_size<<' '<<lazy_calls<<endl;
}
