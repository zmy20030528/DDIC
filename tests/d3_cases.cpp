// Full-sized synthetic D3 fixtures. This translation unit uses the released codec.
#define main table_cli
#include "../srcDDIC/table.cpp"
#undef main
#include <iostream>
#include <random>

int main(int argc,char **argv){
 check(argc==3); string mode=argv[1],dir=argv[2];constexpr int tag=172; // alpha=.03
 vector<double> pc(49152,1e-10);for(int i=0;i<64;i++)pc[i]=.5;
 auto cuts=tables(dir+"/pc",.03);
 if(mode=="cuts"){ofstream f(dir+"/cuts",ios::binary);for(auto v:cuts){f.write((char*)&v.a,4);f.write((char*)&v.b,4);}return 0;}
 vector<Scores> probs(8*49152);auto pn=load<double>(dir+"/pn",8*49152);
 for(int i=0;i<8*49152;i++)for(int b=0;b<2;b++){
    double q=b?pn[i]:1-pn[i],p=b?pc[i/8]:1-pc[i/8];probs[i].logq[b]=log(q);probs[i].inc[b]=log(q/p);
 }
 mt19937 rng(73);array<bool,4> seen{};int found=0;
 for(int n=0;n<4000&&found<4;n++){
  Bytes x(N),y(N),raw(N),post(N);for(int i=0;i<256;i++){x[i]=rng()&1;y[i]=x[i]^((rng()%100)<(n%4==0?0:22));}
  Bytes packet=encode(x.data(),cuts,tag);int nm=0;decodeCity(packet,cuts,probs,y.data(),4,raw.data(),post.data(),nm);
  int id=nm==0?3:nm==1?(post==x?0:2):1;
  if(seen[id]||(id==1&&post!=x)||(id==0&&raw==x))continue;
  seen[id]=true;found++;string stem=dir+"/"+to_string(id);save(stem+".x",x);save(stem+".y",y);save(stem+".d3",packet);
  cout<<id<<" "<<n<<" "<<nm<<" "<<(raw==x)<<" "<<(post==x)<<endl;
 }
 check(found==4);
}
