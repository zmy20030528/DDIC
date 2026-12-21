struct Scoring{
 vector<double> pn;vector<B> sy;vector<float> wa,wb;
 void init(int n){pn=load<double>("city_replay22/dataC/3/pn",8*49152);sy=load<B>("city_replay22/dataC/3/y",n*N);wa=load<float>("city24/3/lat.weights",8*C*C);wb=load<float>("city24/3/rgb.weights",8*C*C);}
 vector<float> side(int i,string mode){vector<float> b(8*N);ifstream f("city24/3/"+mode,ios::binary);f.seekg(size_t(i)*8*N*sizeof(float));check(bool(f.read((char*)b.data(),8*N*sizeof(float))));return b;}
 array<double,3> evaluate(const B* z,const B* sideY,const float* a,const float* b){
  array<double,3> s{};array<float,C> la,lb;
  for(int j=0;j<128;j++)for(int k=7;k>=0;k--){int off=(j*8+k)*C;copy_n(a+off,C,la.begin());copy_n(b+off,C,lb.begin());
   for(int l=0;l<C;l++){int v=min(z[l*128+j]>>(k+1),7);if(v){int u=(k*C+l)*C;for(int ch=0;ch<C;ch++){la[ch]+=v*wa[u+ch];lb[ch]+=v*wb[u+ch];}}}
   for(int c=0;c<C;c++){
    int i=c*128+j;int q=4*((sideY[i]>>k)&1)+2*(j%16&&((sideY[i-1]>>k)&1))+(j%16!=15&&((sideY[i+1]>>k)&1));double p=pn[8*context(i,k,z)+q];int bit=(z[i]>>k)&1;s[0]+=log(bit?p:1-p);
    for(int h=1;h<=2;h++){double L=h==1?la[c]:lb[c];s[h]+=-log1p(exp(-abs(L)))-max(bit?-L:L,0.);}
   }
  }return s;
 }
} audit;
thread_local int sample_id=-1;
struct Outcome{int retained=0,live=0;array<int,3> raw{},post{};double deviation=0;};
vector<Outcome> results;
void crosscheck(const vector<Path>& pool,const vector<int>& ids,const Bytes& d,const B* truth,int gen,int top,int valid){
 int i=sample_id;auto &o=results[i];o.live=ids.size();auto a=audit.side(i,"lat"),b=audit.side(i,"rgb");array<double,3> best{},pass{};array<int,3> pick{-1,-1,-1},keep{-1,-1,-1};
 for(int id:ids){const auto& z=pool[id];auto v=audit.evaluate(z.z.data(),audit.sy.data()+i*N,a.data(),b.data());bool ok=lengthOK(z,d)&&stateOK(z);o.deviation=max(o.deviation,abs(z.score-v[gen]));
  for(int k=0;k<3;k++){if(pick[k]<0||v[k]>best[k]){best[k]=v[k];pick[k]=id;}if(ok&&(keep[k]<0||v[k]>pass[k])){keep[k]=id;pass[k]=v[k];}}
 }
 check(pick[gen]==top&&keep[gen]==valid);
 auto good=[&](int id){return equal(pool[id].z.begin(),pool[id].z.end(),truth);};
 for(int id:ids)if(good(id))o.retained++;
 for(int k=0;k<3;k++){o.raw[k]=!good(pick[k]);o.post[k]=!good(keep[k]<0?pick[k]:keep[k]);}
}
