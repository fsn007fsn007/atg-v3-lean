#include <gmpxx.h>
#include <vector>
#include <iostream>
#include <fstream>
#include <chrono>
#include <cassert>
#include <map>
#include <algorithm>
using namespace std;
using Z=mpz_class;
vector<Z> reverse_sum(const vector<Z>&v){
 vector<Z> l=v,r=v,out(2*v.size()-1);
 int i=0,j=(int)v.size()-1;
 while(i<(int)v.size()&&j>=0){
  if(l[i]==0){i++;continue;}
  if(r[j]==0){j--;continue;}
  Z z=l[i]<r[j]?l[i]:r[j];out[i+j]+=z;l[i]-=z;r[j]-=z;
 }
 for(auto &x:l)assert(x==0);
 for(auto &x:r)assert(x==0);
 while(out.size()>1&&out.back()==0)out.pop_back();
 return out;
}
int main(int argc,char**argv){
 int K=argc>1?stoi(argv[1]):5000;
 ofstream f("ATG_D4_FRONTIER_GMP.csv");
 f<<"k,n,max_first,max_second,high_le_low,shift_reflect_pointwise,unshift_crossing,mirror_curvature\n";
 vector<Z> onto(1,1);unsigned n=0;long long implied=0;int fails=0,shiftfail=0,crossfail=0,curvfail=0;
 map<int,int> hist,firsthist;auto start=chrono::steady_clock::now();
 for(unsigned k=2;k<=(unsigned)K;k++){
  Z a,b;mpz_ui_pow_ui(a.get_mpz_t(),k,n+1);mpz_ui_pow_ui(b.get_mpz_t(),k-1,n+1);
  while(a<=2*b){
   ++n;onto.push_back(0);
   for(unsigned s=n;s>=1;s--)onto[s]=s*(onto[s]+onto[s-1]);
   onto[0]=0;a*=k;b*=k-1;
  }
  assert(n<=k);
  vector<Z>w(n+1);Z choose=1,N=0;
  for(unsigned s=0;s<=n;s++){
   w[s]=choose*onto[s];N+=w[s];
   if(s<n){choose*=k-s;mpz_divexact_ui(choose.get_mpz_t(),choose.get_mpz_t(),s+1);}
  }
  Z ex;mpz_ui_pow_ui(ex.get_mpz_t(),k,n);assert(N==ex);
  auto p=reverse_sum(w),pp=reverse_sum(p);
  int max1=p.size()-1,max2=pp.size()-1;
  Z hi=0,lo=0;for(int i=0;i<(int)p.size();i++){if(i<(int)k)lo+=p[i];if(i>(int)k)hi+=p[i];}
  bool shift=true,cross=true,curv=true,neg=false;
  auto W=[&](int i)->Z{return i>=0&&i<(int)w.size()?w[i]:0;};
  for(int s=0;s<=(int)k/2;s++){
   if(s>=1&&W(s)<W(k+1-s))shift=false;
  }
  for(int s=0;s<=(int)k/2;s++){
   Z z=W(s)-W(k-s);if(z<0)neg=true;else if(z>0&&neg)cross=false;
  }
  // Compare second log-differences at mirrored indices inside common support.
  for(int s=max(2,(int)k-(int)n+1);k<=500&&s<(int)k/2;s++){
   int t=k-s;
   if(t+1>(int)n)continue;
   if(W(s-1)*W(s+1)*W(t)*W(t) < W(t-1)*W(t+1)*W(s)*W(s))curv=false;
  }
  if(max2>2*(int)k)fails++;
  if(!shift)shiftfail++;if(!cross)crossfail++;if(!curv)curvfail++;
  implied+=n;hist[max2-2*k]++;firsthist[max1-k]++;
  f<<k<<","<<n<<","<<max1<<","<<max2<<","<<(hi<=lo)<<","<<shift<<","<<cross<<","<<(k<=500?int(curv):-1)<<"\n";
  if(k%250==0){f.flush();cerr<<k<<" implied "<<implied<<" fails "<<fails<<" shift "<<shiftfail<<" cross "<<crossfail<<" curvature "<<curvfail<<" seconds "<<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<endl;}
 }
 cerr<<"FINAL "<<K<<" "<<implied<<" "<<fails<<" "<<shiftfail<<" "<<crossfail<<" "<<curvfail<<"\n";
 for(auto x:hist)cerr<<"second "<<x.first<<" "<<x.second<<"\n";
 for(auto x:firsthist)cerr<<"first "<<x.first<<" "<<x.second<<"\n";
}
