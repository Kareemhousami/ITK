// 1-D: every line filter against the plain definition. The first and last buffer entries are the border values, as in the image filters.
#include "itkAnchorErodeDilateLine.h"
#include "itkAnchorOpenCloseLine.h"
#include "itkVanHerkGilWermanUtilities.h"
#include <cstdio>
#include <random>
#include <functional>
#include <map>
#include <limits>
using P=int; using V=std::vector<P>;
int main(){
  std::mt19937 g(7); using Le=std::less<P>; using LE=std::less_equal<P>; using Gr=std::greater<P>; using GE=std::greater_equal<P>;
  std::map<std::string,std::map<int,long>> bad; std::map<std::string,std::map<int,long>> badlen; long n=0;
  for(unsigned m=1;m<=15;m+=2) for(unsigned L=3;L<=40;++L) for(int k=0;k<300;++k){ ++n; int hi=k%3==0?2:(k%3==1?5:100);
    for(int op=0;op<2;++op){ // 0 opening/erosion, 1 closing/dilation
      P B=op?std::numeric_limits<P>::lowest():std::numeric_limits<P>::max(); V x(L); for(auto&v:x) v=g()%hi; x[0]=x[L-1]=B; int h=m/2;
      auto better=[&](P a,P b){return op?a>b:a<b;};
      V e(L),o(L); for(int i=0;i<(int)L;++i){ P b=x[i]; for(int j=std::max(0,i-h);j<=std::min<int>(L-1,i+h);++j) if(better(x[j],b)) b=x[j]; e[i]=b; }
      for(int i=1;i<(int)L-1;++i){ P b=e[i]; for(int j=std::max(1,i-h);j<=std::min<int>(L-2,i+h);++j) if(better(b,e[j])) b=e[j]; o[i]=b; }
      auto cmp=[&](const V&r,const V&t,const char*nm){ for(unsigned i=1;i+1<L;++i) if(r[i]!=t[i]){ ++bad[nm][m]; ++badlen[nm][(int)L-(int)h]; return; } };
      V in=x,out(L+50,-777); in.resize(L+50,-555);
      if(op){ itk::AnchorErodeDilateLine<P,Gr> d; d.SetSize(m); d.DoLine(out,in,L);} else { itk::AnchorErodeDilateLine<P,Le> d; d.SetSize(m); d.DoLine(out,in,L);} cmp(out,e,op?"anchor dilate line":"anchor erode line");
      V b=x; b.resize(L+50, op?1000:-1000);
      if(L!=unsigned(h+1)||getenv("ALL")){ if(op){ itk::AnchorOpenCloseLine<P,Gr> d; d.SetSize(m); d.DoLine(b,L);} else { itk::AnchorOpenCloseLine<P,Le> d; d.SetSize(m); d.DoLine(b,L);} cmp(b,o,op?"anchor close line":"anchor open line"); }
    } }
  std::printf("CASE lines tested %ld\n",n*2);
  for(auto&a:bad){ std::printf("CASE %s wrong by size:",a.first.c_str()); for(auto&q:a.second) std::printf(" %d:%ld",q.first,q.second); std::printf(" | by length - size/2:"); for(auto&q:badlen[a.first]) std::printf(" %d:%ld",q.first,q.second); std::puts(""); }
  return 0; }
